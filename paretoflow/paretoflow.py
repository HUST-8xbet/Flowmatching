"""
This file contains the implementation of the ParetoFlowSampler class,
which is used to generate samples
"""

import math
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from paretoflow.flow import train_flow_matching
from paretoflow.flow_net import FlowMatching
from paretoflow.multiple_model_predictor import train_proxies
from paretoflow.multiple_model_predictor_net import MultipleModels
from paretoflow.paretoflow_utils import get_N_non_dominated_solutions
from paretoflow.task import Task
from paretoflow.utils import (
    min_max_denormalize,
    min_max_normalize,
    to_integers,
    to_logits,
    z_score_denormalize,
    z_score_normalize,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SoftCrossover(nn.Module):
    """Parameter-free attention over particles with nearby objective weights."""

    def __init__(self, temperature: float = 0.25):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        values: torch.Tensor,
        losses: torch.Tensor,
        neighborhood_indices: torch.Tensor,
        blend: float,
    ) -> torch.Tensor:
        neighbor_values = values[neighborhood_indices]
        neighbor_losses = losses[neighborhood_indices]
        attention = torch.softmax(
            -neighbor_losses / max(self.temperature, 1e-6), dim=1
        )
        mixed = torch.sum(attention.unsqueeze(-1) * neighbor_values, dim=1)
        return (1.0 - blend) * values + blend * mixed


def _cola_conflict_aware_gradients(
    gradients: torch.Tensor,
    neighborhood_indices: torch.Tensor,
    conflict_boundary: float = 0.0,
    conflict_strength: float = 0.0,
) -> torch.Tensor:
    """
    COLA-inspired conflict-aware objective guidance.

    COLA regularizes value-function updates when the optimization directions
    induced by two preferences conflict. In EvoFlow we do not have a MORL
    value-function update, so we adapt the same idea to sampling-time guidance:
    if the Tchebycheff gradients of nearby preference particles point in
    conflicting directions, we softly project the current guidance direction
    toward the conflict boundary before applying the ODE update.

    Args:
        gradients: normalized per-particle guidance gradients, shape (N, D).
        neighborhood_indices: KNN indices in preference space, shape (N, K).
        conflict_boundary: cosine threshold c. Directions with cosine < c are
            treated as conflicting. c=0 means only obtuse directions conflict.
        conflict_strength: interpolation strength in [0, 1]. 0 disables this
            correction and recovers the original EvoFlow guidance.
    """
    if conflict_strength <= 0.0:
        return gradients

    strength = float(max(0.0, min(1.0, conflict_strength)))
    neighbors = gradients[neighborhood_indices]
    self_grad = gradients.unsqueeze(1)

    cosine = torch.sum(self_grad * neighbors, dim=-1, keepdim=True)
    conflict = (float(conflict_boundary) - cosine).clamp_min(0.0)
    if torch.count_nonzero(conflict).item() == 0:
        return gradients

    # Boundary projection: for normalized neighbor direction g_j, replacing
    # g_i by g_i - (cos(g_i,g_j)-c) g_j moves the pairwise cosine toward c.
    # We average this correction over conflicting preference-neighbors.
    correction = (conflict * neighbors).sum(dim=1)
    denom = conflict.sum(dim=1).clamp_min(1e-8)
    correction = correction / denom

    adjusted = gradients + strength * correction
    norm = adjusted.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return adjusted / norm


class ParetoFlow:
    """
    This class contains the implementation of the ParetoFlow class,
    which is used to generate samples.
    """

    def __init__(
        self,
        task: Task,
        load_pretrained_fm: bool = False,
        load_pretrained_proxies: bool = False,
        fm_model: nn.Module = None,
        proxies: MultipleModels | List[nn.Module] = None,
        validation_size: int = 1000,
        sigma: float = 0.0,
        vnet: nn.Module = None,
        time_embedding: nn.Module = None,
    ):
        """
        Initialize the ParetoFlow class
        :param task: Task: the task to solve with ParetoFlow
        :param load_pretrained_fm: bool: whether to load the pretrained flow matching model
        :param load_pretrained_proxies: bool: whether to load the pretrained proxy models
        :param fm_model: nn.Module: the flow matching model
        :param proxies: MultipleModels | List[nn.Module]: the proxy models
        :param validation_size: int: the size of the validation set
        :param sigma: float: the sigma parameter
        :param vnet: nn.Module: the vnet model
        :param time_embedding: nn.Module: the time embedding model
        """
        self.device = device
        self.validation_size = validation_size
        self.task = task

        # Handle the flow matching model
        # Load the pretrained models
        if load_pretrained_fm:
            # Assert that the models are provided
            assert fm_model is not None, "fm_model is not provided."
            # If the pretrained models are trained by our package
            if isinstance(fm_model, FlowMatching):
                self.fm_model = fm_model.to(device)
                self.D = fm_model.D
                self.sigma = fm_model.sigma
                self.vnet = fm_model.vnet
                self.time_embedding = fm_model.time_embedding
            # If the pretrained models are trained by other packages
            else:
                # Must have the D, sigma, vnet, and time_embedding
                assert sigma is not None, "sigma is not provided."
                assert vnet is not None, "vnet is not provided."
                assert time_embedding is not None, "time_embedding is not provided."
                self.fm_model = fm_model.to(device)
                self.D = task.n_dim
                self.sigma = sigma
                self.vnet = vnet
                self.time_embedding = time_embedding
        # If the pretrained models are not provided, we need to train the models
        else:
            # Train the generative flow matching model
            print(f"Training the flow matching model for {task.name}...")
            val_loss, saved_path, fm_model = train_flow_matching(
                task.input_x,
                device,
                task.name,
                validation_size=self.validation_size,
            )
            print(f"Finished training the flow matching model for {task.name}.")
            print(f"Saved the flow matching model to {saved_path}.")
            self.fm_model = fm_model.to(device)
            self.D = fm_model.D
            self.sigma = fm_model.sigma
            self.vnet = fm_model.vnet
            self.time_embedding = fm_model.time_embedding

        # Handle the proxy models
        # Load the pretrained models
        if load_pretrained_proxies:
            # Assert that the models are provided
            assert proxies is not None, "proxies is not provided."
            # If the pretrained models are trained by our package
            if isinstance(proxies, MultipleModels):
                self.proxies = proxies.to(device)
                self.classifiers = [
                    proxy.to(self.device) for proxy in proxies.obj2model.values()
                ]
            # If the pretrained models are trained by other packages
            else:
                self.proxies = proxies
                self.classifiers = [proxy.to(self.device) for proxy in proxies]
        # If the pretrained models are not provided, we need to train the models
        else:
            print(f"Training the proxy models for {task.name}...")
            saved_path, model = train_proxies(task.input_x, task.input_y, task.name)
            print(f"Finished training the proxy models for {task.name}.")
            print(f"Saved the proxy models to {saved_path}.")
            self.proxies = model
            self.classifiers = [
                proxy.to(self.device) for proxy in model.obj2model.values()
            ]

    def _weighted_conditional_vnet(
        self,
        x_t: torch.Tensor,
        t: float,
        weights: torch.Tensor,
        gamma: float = 2.0,
        t_threshold: float = 0.8,
        **kwargs,
    ) -> torch.Tensor:
        """
        x_t: the noise sample at time t
        t: the time
        classifiers: a list of classifiers, each is a function that
        takes x and returns the score on the i-th objective
        weights: the weights for each objective
        return: the conditional vector field at time t

        Since we know u_t(x|x_1) = (x_1 - (1 - sigma) * x) / (1 - (1 - sigma) * t)
        We can solve for x_1

        For the classifiers guidance, since we are using the proxy models,
        they are not outputting the probabilities but the scores.
        However, we can treat them as when conditioning on score of 1,
        the predicted scores is the probability of the sample has the score of 1.
        Therefore, we can use the log-likelihood to guide the sampling process
        """
        x_t_ = x_t.detach().requires_grad_(True)
        # to calculate the gradients of x_t, start a new computation graph,
        # shape: (batch_size, D)
        with torch.no_grad():
            time_embedding = self.time_embedding(
                torch.Tensor([t]).to(x_t_.device)
            )  # shape: (batch_size, D)
            x_t_with_time_embedding = (
                x_t_.detach().data + time_embedding
            )  # shape: (batch_size, D)
            # Since the classifiers are trained for x_1, we need to convert the samples
            # to x_1 first
            u_t = self.vnet(x_t_with_time_embedding)  # shape: (batch_size, D)
            if t < t_threshold:
                return u_t
        x_1 = (
            u_t * (1 - (1 - self.sigma) * t) + (1 - self.sigma) * x_t_
        )  # to use eq6 in the paper, x_1 is a function of x_t_, shape: (batch_size, D)

        # calculate the scores from the classifiers as eq 9 in the paper, don't need log here
        scores = []  # shape: (batch_size, len(classifiers))
        for classifier in self.classifiers:
            scores.append(-1 * classifier(x_1))
        # shape: (batch_size, len(classifiers))
        scores = torch.stack(scores, dim=1).squeeze()
        log_value = scores * weights  # shape: (batch_size, len(classifiers))
        log_value = torch.sum(log_value, dim=1)  # shape: (batch_size)
        log_value = torch.sum(
            log_value
        )  # need a summation again since backward only supported for scalar value, shape: scalar
        log_value.backward()

        return (
            u_t + gamma * (1 - t) / max(t, kwargs["delta_t"]) * x_t_.grad
        )  # align eq5 in the paper, shape: (batch_size, D)

    @classmethod
    def _get_neighborhood_indices(
        cls,
        weight: torch.Tensor,
        objectives_weights: torch.Tensor,
        K: int,
        distance: str = "cosine",
    ) -> torch.Tensor:
        """
        weight: the weight for the objective
        objectives_weights: the weights for each objective
        K: the number of samples we want to include in the neighborhood
        distance: the distance metric to calculate the distance
        between the weight and the weights of the objectives. The default is cosine angle
        distance, but can be changed to Euclidean distance
        return: the indices of the neighborhood samples
        """
        if distance == "cosine":
            # calculate the cosine similarity between the weight and the weights of
            # the objectives
            cos = nn.CosineSimilarity(dim=1)
            cos_similarities = cos(objectives_weights, weight.unsqueeze(0))
            # sort the cosine similarities and get the indices of the K nearest neighbors
            _, indices = torch.topk(cos_similarities, K, largest=True)
            return indices

        if distance == "euclidean":
            # calculate the distance between the weight and the weights of
            # the objectives based on the Euclidean distance
            distances = torch.norm(objectives_weights - weight, dim=1)
            # sort the distances and get the indices of the K nearest neighbors
            _, indices = torch.topk(distances, K, largest=False)
            return indices

    # Get Objectives Weights and Number of Samples we want to generate
    @classmethod
    def _calculate_objectives_weights(
        cls, M: int, num_solutions: int, seed: int = 0
    ) -> Tuple[torch.Tensor, int]:
        """
        Generate exactly ``num_solutions`` low-discrepancy directions on the
        objective simplex. Extreme directions are included explicitly.
        """
        if M < 1:
            raise ValueError("M must be positive")
        if num_solutions < 1:
            raise ValueError("num_solutions must be positive")

        n_extreme = min(M, num_solutions)
        extremes = torch.eye(M, dtype=torch.float32)[:n_extreme]
        n_interior = num_solutions - n_extreme

        if n_interior:
            engine = torch.quasirandom.SobolEngine(
                dimension=M, scramble=True, seed=seed
            )
            draw_count = 1 << math.ceil(math.log2(n_interior))
            uniform = engine.draw_base2(int(math.log2(draw_count)))[:n_interior]
            uniform = uniform.clamp(
                torch.finfo(uniform.dtype).eps,
                1.0 - torch.finfo(uniform.dtype).eps,
            )
            exponential = -torch.log(uniform)
            interior = exponential / exponential.sum(dim=1, keepdim=True)
            objectives_weights = torch.cat((extremes, interior), dim=0)
        else:
            objectives_weights = extremes

        objectives_weights = objectives_weights.to(device)
        return objectives_weights, num_solutions

    @classmethod
    def _calculate_angles(cls, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        a: the first tensor, shape: (n, D)
        b: the second tensor, shape: (n, D)
        return: the angle between the two tensors, shape: (n, 1)
        """
        inner_product = (a * b).sum(dim=1)
        a_norm = a.pow(2).sum(dim=1).pow(0.5)
        b_norm = b.pow(2).sum(dim=1).pow(0.5)
        cos = inner_product / (a_norm * b_norm)
        angle = torch.acos(cos)
        return angle.unsqueeze(1)

    @classmethod
    def _get_ts_and_delta_t(
        cls, T: int, t_threshold: float = 0.8, adaptive: bool = False
    ) -> Tuple[torch.Tensor, Callable]:
        """
        T: the number of steps to generate the samples
        t_threshold: the threshold to switch the sampling method
        adaptive: whether to use the adaptive time steps
        return: the time steps and the step size
        """
        if T < 1:
            raise ValueError("T must be at least 1")
        if adaptive:
            threshold = min(max(t_threshold, 0.0), 1.0)
            if threshold == 0.0 or threshold == 1.0:
                ts = torch.linspace(0.0, 1.0, T + 1)
                d_t = ts[1] - ts[0]

                def delta_t(t):
                    return d_t

                return ts, delta_t

            first_steps = min(max(int(round(T * threshold)), 1), T)
            second_steps = T - first_steps
            ts1 = torch.linspace(0.0, threshold, first_steps + 1)
            if second_steps:
                ts2 = torch.linspace(threshold, 1.0, second_steps + 1)[1:]
                ts = torch.cat((ts1, ts2))
            else:
                ts = ts1
            delta_t1 = ts1[1] - ts1[0]
            delta_t2 = (
                ts2[0] - ts1[-1] if second_steps else delta_t1
            )

            def delta_t(t):
                if t < t_threshold:
                    return delta_t1
                return delta_t2

            return ts, delta_t
        else:
            ts = torch.linspace(0.0, 1.0, T + 1)
            d_t = ts[1] - ts[0]

            def delta_t(t):
                return d_t

            return ts, delta_t

    def _initialize_pareto_set(
        self,
        batch_size: int,
        objectives_weights: torch.Tensor = None,
        methods: str = "d_best",
        all_x: np.ndarray = None,
        all_y: np.ndarray = None,
    ) -> List[Tuple[torch.Tensor, float]]:
        """
        batch_size: the number of samples we want to generate
        objectives_weights: the weights for each objective
        methods: the method to initialize the pareto set
        all_x: the existing solutions
        all_y: the existing scores
        return: the pareto set of the generated samples
        """

        # Initialize the pareto set with empty values
        if methods == "empty_init":
            pareto_set = [(torch.empty(self.D), float("-inf"))] * batch_size
            return pareto_set
        # Initialize the pareto set with the existing best samples from the offline dataset
        elif methods == "d_best":
            assert (
                objectives_weights is not None
            ), "Error: The objectives_weights_list should be provided"
            assert (
                len(objectives_weights) == batch_size
            ), "Error: Length of objectives_weights_list must equal batch_size"

            # Get all solutions from the offline dataset
            all_x, all_y = get_N_non_dominated_solutions(
                N=batch_size, all_x=all_x, all_y=all_y
            )

            # Convert to tensors
            all_x = torch.tensor(all_x).to(device)
            all_y = torch.tensor(all_y).to(device)

            # Initialize Pareto set
            pareto_set = []
            remaining_indices = torch.arange(all_x.size(0)).to(device)

            for i in range(batch_size):
                weights = objectives_weights[i].to(
                    device
                )  # Weight vector for position i

                # Compute scalarized scores
                scalarized_scores = torch.matmul(all_y, weights)

                # Select the candidate with the best scalarized score
                best_index = torch.argmax(scalarized_scores)
                best_x = all_x[best_index]
                best_score = scalarized_scores[best_index]

                # Add to Pareto set
                pareto_set.append((best_x, best_score))

                # Remove the selected candidate from consideration
                mask = torch.ones(all_x.size(0), dtype=torch.bool).to(device)
                mask[best_index] = False
                all_x = all_x[mask]
                all_y = all_y[mask]
                remaining_indices = remaining_indices[mask]

            return pareto_set
        else:
            raise ValueError("Invalid method for initializing the pareto set")

    @classmethod
    def _all_neighborhood_indices(
        cls,
        batch_size: int,
        objectives_weights: torch.Tensor,
        K: int,
        distance: str = "cosine",
    ) -> torch.Tensor:
        """
        batch_size: the number of samples we want to generate
        objectives_weights: the weights for each objective
        K: the number of samples we want to include in the neighborhood
        distance: the distance metric to calculate the distance
        between the weight and the weights of the objectives. The default is cosine angle
        distance, but can be changed to Euclidean distance
        return: the indices of the neighborhood samples
        """
        # Calculate the neighborhood of the diverse samples
        neighborhood_indices = []
        for i in range(batch_size):
            neighborhood_indices.append(
                cls._get_neighborhood_indices(
                    objectives_weights[i],
                    objectives_weights,
                    K,
                    distance=distance,
                )
            )
        # shape: (batch_size, K)
        neighborhood_indices = torch.stack(neighborhood_indices, dim=0)
        return neighborhood_indices

    def _calculate_scores(
        self,
        batch_size: int,
        t: float,
        O: int,
        batch_diverse_samples: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        batch_size: the number of samples we want to generate
        t: the time
        O: the number of offspring samples we want to generate
        batch_diverse_samples: the diverse samples
        return: the scores for the samples, merged_samples_x_1, shape: (batch_size * O, D)
        """
        # Predict the scores for the diverse samples
        scores = []  # shape: (batch_size, O, len(classifiers))
        # shape: (batch_size * O, D)
        merged_samples = batch_diverse_samples.view(-1, self.D)
        with torch.no_grad():
            # Since the classifiers are trained for x_1, we need to convert the samples
            # to x_1 first
            # shape: (batch_size * O, D)
            time_embedding = self.time_embedding(
                torch.Tensor([t]).to(merged_samples.device)
            ).repeat(batch_size * O, 1)
            # shape: (batch_size * O, D)
            merged_samples_with_time_embedding = merged_samples + time_embedding
            # shape: (batch_size * O, D)
            merged_samples_u_t = self.vnet(merged_samples_with_time_embedding)
            merged_samples_x_1 = (
                merged_samples_u_t * (1 - (1 - self.sigma) * t)
                + (1 - self.sigma) * merged_samples
            )
            if "need_repair" in kwargs and kwargs["need_repair"]:
                xl = kwargs["xl"]
                xu = kwargs["xu"]
                merged_samples_x_1 = torch.clip(merged_samples_x_1, xl, xu)
            for classifier in self.classifiers:
                scores.append(-1 * classifier(merged_samples_x_1))

        # shape: (batch_size * O, len(classifiers))
        scores = torch.stack(scores, dim=1)
        # shape: (batch_size, O, len(classifiers))
        scores = scores.view(batch_size, O, len(self.classifiers))
        # shape: (batch_size, O, len(classifiers))
        merged_samples_x_1 = merged_samples_x_1.view(batch_size, O, self.D)

        return scores, merged_samples_x_1

    @classmethod
    def _get_angle_filter_mask(
        cls, angles: torch.Tensor, phi: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """
        angles: the angles between the predicted scores and the i-th objective weights
        phi: the threshold for the angles
        batch_size: the number of samples we want to generate
        return: the filter mask for the angles
        """
        # shape: (batch_size, K * O, 1)
        angle_filter_mask = angles <= (1 / 2 * phi.unsqueeze(1))
        # # Set mask to all False
        # angle_filter_mask[:] = False
        # If there is no sample that satisfies the condition,
        # we keep the sample with the smallest angle
        # shape: (batch_size, 1)
        for i in range(batch_size):
            angle_filter_mask[i, torch.argmin(angles[i])] = True
        # If the angle is smaller than phi_i, we keep the sample, otherwise we set the score to -inf
        return angle_filter_mask

    def _repair_boundary(
        self, solutions: torch.Tensor, t: float, xl: torch.Tensor, xu: torch.Tensor
    ) -> torch.Tensor:
        """
        solutions: the solutions to be repaired  # shape: (batch_size * O, D)
        xl: the lower bound of the solutions
        xu: the upper bound of the solutions
        t: the time
        return: the repaired solutions # shape: (batch_size * O, D)
        """
        # Calculate the lower bound and upper bound at time t
        # shape: (batch_size * O, D), get u_t first
        with torch.no_grad():
            time_embedding = self.time_embedding(
                torch.Tensor([t]).to(solutions.device)
            ).repeat(solutions.shape[0], 1)
            solutions_with_time_embedding = solutions + time_embedding
            u_t = self.vnet(solutions_with_time_embedding)

        # Calculate xl and xu at time t
        xl_t = (xl - (1 - (1 - self.sigma) * t) * u_t) / (1 - self.sigma)
        xu_t = (xu - (1 - (1 - self.sigma) * t) * u_t) / (1 - self.sigma)

        # Repair the boundary of the solutions
        # shape: (batch_size * O, D)
        x_t = torch.clip(solutions, xl_t, xu_t)

        return x_t

    @classmethod
    def _check_duplicates(cls, pareto_set: List[Tuple[torch.Tensor, float]]):
        """
        pareto_set: the pareto set to be checked. Tuple of (solution, score),
        solution is a tensor, score is a float
        return: the number of duplicates in the pareto set
        """
        # Get all solutions, change dtype to float tensor
        solutions = [solution[0].float() for solution in pareto_set]
        # Check duplicates, if the two tensors are close enough, we consider them as duplicates
        unique_solutions = []
        for solution in solutions:
            if unique_solutions == []:
                unique_solutions.append(solution)
                continue
            else:
                is_duplicate = False
                for unique_solution in unique_solutions:
                    if torch.allclose(solution, unique_solution, atol=1e-3):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_solutions.append(solution)
        return len(solutions) - len(unique_solutions)

    @classmethod
    def _remove_duplicates(cls, pareto_set: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        pareto_set: the pareto set to be checked. List of solutions, each is a tensor
        return: the pareto set without duplicates
        """
        pareto_set = [solution.float() for solution in pareto_set]
        unique_solutions = []
        for solution in pareto_set:
            if unique_solutions == []:
                unique_solutions.append(solution)
                continue
            else:
                is_duplicate = False
                for unique_solution in unique_solutions:
                    if torch.allclose(solution, unique_solution, atol=1e-3):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_solutions.append(solution)
        return unique_solutions

    def _sample_base(self, x_1: torch.Tensor, seed: int = 0) -> torch.Tensor:
        """
        Sample from the base distribution
        :param x_1: torch.Tensor: the input tensor
        :return: torch.Tensor: the output tensor
        """
        n, dimension = x_1.shape
        engine = torch.quasirandom.SobolEngine(
            dimension=dimension, scramble=True, seed=seed
        )
        draw_count = 1 << math.ceil(math.log2(n))
        uniform = engine.draw_base2(int(math.log2(draw_count)))[:n]
        uniform = uniform.to(device=x_1.device, dtype=x_1.dtype)
        eps = torch.finfo(uniform.dtype).eps
        uniform = uniform.clamp(eps, 1.0 - eps)
        return math.sqrt(2.0) * torch.erfinv(2.0 * uniform - 1.0)

    def sample(
        self,
        T: int = 10,
        O: int = 5,
        K: int = 0,
        num_solutions: int = 256,
        distance: str = "cosine",
        g_t: float = 0.1,
        init_method: str = "d_best",
        t_threshold: float = 0.8,
        adaptive: bool = False,
        gamma: float = 2.0,
        sobol_seed: int = 0,
        crossover_strength: float = 0.1,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.03,
        mutation_patience: int = 2,
        cola_conflict_boundary: float = 0.0,
        cola_conflict_strength: float = 0.0,
    ) -> List[torch.Tensor]:
        """
        T: the number of steps to generate the samples
        O: the number of offspring samples we want to generate
        K: the number of samples we want to include in the neighborhood
        num_solutions: the number of new solutions we want to keep in the final pareto set
        distance: the distance metric to calculate the distance
        between the weight and the weights of the objectives. The default is cosine angle
        distance, but can be changed to Euclidean distance
        g_t: the noise level
        init_method: the method to initialize the pareto set
        t_threshold: the threshold to switch the sampling method
        adaptive: whether to use the adaptive time steps
        gamma: the gamma parameter
        sobol_seed: seed used to scramble both Sobol sequences
        crossover_strength: residual strength of neighborhood attention
        mutation_rate: maximum fraction of weights mutated in one step
        mutation_scale: standard deviation of weight mutation
        mutation_patience: number of non-improving steps before mutation
        cola_conflict_boundary: COLA-style cosine boundary c for detecting
            conflicting objective-guidance directions among preference neighbors
        cola_conflict_strength: strength of the COLA-style conflict correction.
            0 disables it and recovers the original EvoFlow sampler
        return: the pareto set of the generated samples
        """
        if T < 1:
            raise ValueError("T must be at least 1")
        if not 0.0 <= crossover_strength <= 1.0:
            raise ValueError("crossover_strength must be in [0, 1]")
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if not 0.0 <= cola_conflict_strength <= 1.0:
            raise ValueError("cola_conflict_strength must be in [0, 1]")

        all_x = self.task.input_x.copy()
        all_y = self.task.input_y.copy()
        xl = self.task.xl.copy()
        xu = self.task.xu.copy()

        if K == 0:
            K = len(self.classifiers) + 1
        # Obtain objectives weights and the number of samples we want to generate
        # shape: (batch_size, len(classifiers))
        objectives_weights, batch_size = ParetoFlow._calculate_objectives_weights(
            len(self.classifiers), num_solutions, seed=sobol_seed
        )
        K = min(max(K, 2), batch_size)

        # Calculate the neighborhood of the diverse samples
        # shape: (batch_size, K)
        neighborhood_indices = ParetoFlow._all_neighborhood_indices(
            batch_size, objectives_weights, K, distance=distance
        )

        ts, delta_t = ParetoFlow._get_ts_and_delta_t(
            T, t_threshold=t_threshold, adaptive=adaptive
        )

        # Precompute lower bound and upper bound for the repair method
        if xl is not None and xu is not None:
            # shape: (D)
            if self.task.is_discrete:
                need_repair = False
                xl = None
                xu = None
            else:
                if self.task.normalize_x:
                    if self.task.normalization_method == "z_score":
                        xl = (xl - self.task.x_mean) / self.task.x_std
                        xu = (xu - self.task.x_mean) / self.task.x_std
                    elif self.task.normalization_method == "min_max":
                        scale = self.task.x_max - self.task.x_min
                        xl = (xl - self.task.x_min) / scale
                        xu = (xu - self.task.x_min) / scale
                xl = torch.as_tensor(xl, device=device, dtype=torch.float32).squeeze()
                xu = torch.as_tensor(xu, device=device, dtype=torch.float32).squeeze()
                need_repair = True
        else:
            xl = None
            xu = None
            need_repair = False

        ideal_point = torch.as_tensor(
            np.min(all_y, axis=0), device=device, dtype=torch.float32
        )
        crossover = SoftCrossover().to(device)
        previous_losses = None
        stagnation = torch.zeros(batch_size, device=device, dtype=torch.long)
        protected = torch.arange(min(len(self.classifiers), batch_size), device=device)

        with tqdm(total=T, desc="Evolutionary Flow Sampling", unit="step") as pbar:
            x_t = self._sample_base(
                torch.empty(batch_size, self.D, device=device), seed=sobol_seed
            )

            for step in range(T):
                t = ts[step].to(device)
                t_next = ts[step + 1].to(device)
                t_val = float(t.item())
                dt = float((t_next - t).item())

                x_for_grad = x_t.detach().requires_grad_(True)
                with torch.no_grad():
                    time_embedding = self.time_embedding(t.reshape(1))
                    v_model = self.vnet(x_for_grad.detach() + time_embedding)

                x_1_hat = (
                    v_model * (1.0 - (1.0 - self.sigma) * t_val)
                    + (1.0 - self.sigma) * x_for_grad
                )
                if need_repair:
                    x_1_hat = torch.clamp(x_1_hat, xl, xu)

                predicted_costs = torch.cat(
                    [classifier(x_1_hat) for classifier in self.classifiers], dim=1
                )
                deviation = torch.abs(predicted_costs - ideal_point)
                tch_loss = torch.max(
                    objectives_weights * deviation, dim=1
                ).values
                grad_x = torch.autograd.grad(tch_loss.sum(), x_for_grad)[0]
                grad_scale = grad_x.norm(dim=1, keepdim=True).clamp_min(1e-8)
                grad_x = grad_x / grad_scale
                grad_x = _cola_conflict_aware_gradients(
                    grad_x,
                    neighborhood_indices,
                    conflict_boundary=cola_conflict_boundary,
                    conflict_strength=cola_conflict_strength,
                )

                lambda_t = gamma * (float(t_next.item()) ** 2)
                v_guided = v_model - lambda_t * grad_x
                with torch.no_grad():
                    blend = crossover_strength * t_val
                    v_guided = crossover(
                        v_guided,
                        tch_loss.detach(),
                        neighborhood_indices,
                        blend=blend,
                    )

                    current_losses = tch_loss.detach()
                    if previous_losses is not None:
                        improved = current_losses < previous_losses - 1e-4
                        stagnation = torch.where(
                            improved, torch.zeros_like(stagnation), stagnation + 1
                        )

                        candidates = torch.where(stagnation >= mutation_patience)[0]
                        if protected.numel():
                            candidates = candidates[
                                ~torch.isin(candidates, protected)
                            ]
                        max_mutations = max(
                            1, int(math.ceil(mutation_rate * batch_size))
                        )
                        if candidates.numel() > max_mutations:
                            order = torch.argsort(
                                current_losses[candidates], descending=True
                            )
                            candidates = candidates[order[:max_mutations]]

                        for index in candidates.tolist():
                            neighbors = neighborhood_indices[index]
                            donor = neighbors[
                                torch.argmin(current_losses[neighbors])
                            ]
                            mutated = objectives_weights[donor].clone()
                            mutated += mutation_scale * torch.randn_like(mutated)
                            mutated = mutated.clamp_min(1e-6)
                            objectives_weights[index] = mutated / mutated.sum()
                            stagnation[index] = 0

                        if candidates.numel():
                            neighborhood_indices = (
                                ParetoFlow._all_neighborhood_indices(
                                    batch_size,
                                    objectives_weights,
                                    K,
                                    distance=distance,
                                )
                            )
                    previous_losses = current_losses

                    x_t = x_t + v_guided * dt
                    if need_repair:
                        x_t = self._repair_boundary(
                            x_t,
                            t_next,
                            xl.unsqueeze(0).expand(batch_size, -1),
                            xu.unsqueeze(0).expand(batch_size, -1),
                        )
                pbar.update(1)

        res_x = x_t
        res_y = []
        with torch.no_grad():
            for classifier in self.classifiers:
                res_y.append(classifier(res_x.to(device)))
        res_y = torch.cat(res_y, dim=1)

        res_x = res_x.cpu().detach().numpy()
        res_y = res_y.cpu().detach().numpy()

        # Non-dominated sorting is only needed if a future sampler emits an
        # oversized population. The current flow emits exactly num_solutions.
        if len(res_y) > num_solutions:
            res_x, res_y = get_N_non_dominated_solutions(
                num_solutions, res_x, res_y
            )
        visible_masks = np.ones(len(res_y))
        visible_masks[np.where(np.logical_or(np.isinf(res_y), np.isnan(res_y)))[0]] = 0
        visible_masks[np.where(np.logical_or(np.isinf(res_x), np.isnan(res_x)))[0]] = 0
        res_x = res_x[np.where(visible_masks == 1)[0]]
        res_y = res_y[np.where(visible_masks == 1)[0]]

        # Denormalize
        if self.task.normalize_x:
            if self.task.normalization_method == "z_score":
                res_x = z_score_denormalize(res_x, self.task.x_mean, self.task.x_std)
            elif self.task.normalization_method == "min_max":
                res_x = min_max_denormalize(res_x, self.task.x_min, self.task.x_max)
        if self.task.normalize_y:
            if self.task.normalization_method == "z_score":
                res_y = z_score_denormalize(res_y, self.task.y_mean, self.task.y_std)
            elif self.task.normalization_method == "min_max":
                res_y = min_max_denormalize(res_y, self.task.y_min, self.task.y_max)

        # Handle discrete data
        if self.task.is_discrete:
            res_x = to_integers(res_x, self.task.num_classes_on_each_position)

        return res_x, res_y
