import numpy as np
import torch
import torch.nn as nn
from pytorch3d.transforms import quaternion_to_matrix
from simple_knn._C import distCUDA2

from edgegaussian_utils.general_utils import inverse_sigmoid
from .decouple_gaussian_model import SuGaR


class SD_2dgsDensifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def densify_and_split(self, iteration, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

    def dy_densify_and_split(self, iteration, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

    def densify_and_prune(self, iteration, grad_threshold: float = None, min_opacity: float = None, extent: float = None,
                          max_screen_size: int = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        grads = self.points_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, grad_threshold, extent)
        self.densify_and_split(iteration, grads, grad_threshold, extent)

        dy_grads = self.dy_points_gradient_accum / self.dy_denom
        dy_grads[dy_grads.isnan()] = 0.0
        self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
        self.dy_densify_and_split(iteration, dy_grads, grad_threshold, extent)

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
            big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

            dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
            dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
            dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()


class SD_PolyDensifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest",
            "trbf_center",
            "trbf_scale",
            "point_motion",
            "rotation_motion",
            "color_motion"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 new_point_motion=None, new_rotation_motion=None, new_color_motion=None
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest,
            "trbf_center": new_trbf_center,
            "trbf_scale": new_trbf_scale,
            "point_motion": new_point_motion,
            "rotation_motion": new_rotation_motion,
            "color_motion": new_color_motion
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]
        # new_trbf_center = self.model._trbf_center[selected_pts_mask]
        # new_trbf_scale = self.model._trbf_scale[selected_pts_mask]
        new_trbf_center = None
        new_trbf_scale = None
        # new_point_motion = self.model._point_motion[selected_pts_mask]
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask]
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask]
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

    def densify_and_split(self, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

    def dy_densify_and_split(self, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        # stds_t = self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1)
        # means_t = torch.zeros((stds_t.size(0), 1), device="cuda")
        # new_trbf_center = torch.normal(mean=means_t, std=stds_t) + self.model._trbf_center[selected_pts_mask].repeat(N, 1)
        # new_trbf_scale = self.model.scale_inverse_activation(self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_trbf_center = None
        new_trbf_scale = None

        # new_point_motion = self.model._point_motion[selected_pts_mask].repeat(N, 1)
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask].repeat(N, 1)
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask].repeat(N, 1)
        # new_color_motion = self.model.scale_inverse_activation(self.model.scale_activation(self.model._color_motion)[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

    def densify_and_prune(self, dy_num_thre, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        if self.model.n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(grads, grad_threshold, extent)

        if self.model.n_dy_points <= dy_num_thre:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(dy_grads, grad_threshold, extent)

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        # dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
        #     big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        #     #
        #     dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
        #     dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
        #     dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        self.prune_st_points(prune_mask)
        # self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()


class SD_BlurDensifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest",
            "trbf_center",
            "trbf_scale",
            "point_motion",
            "rotation_motion",
            "color_motion"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 new_point_motion=None, new_rotation_motion=None, new_color_motion=None
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest,
            "trbf_center": new_trbf_center,
            "trbf_scale": new_trbf_scale,
            "point_motion": new_point_motion,
            "rotation_motion": new_rotation_motion,
            "color_motion": new_color_motion
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]
        # new_trbf_center = self.model._trbf_center[selected_pts_mask]
        # new_trbf_scale = self.model._trbf_scale[selected_pts_mask]
        new_trbf_center = None
        new_trbf_scale = None
        # new_point_motion = self.model._point_motion[selected_pts_mask]
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask]
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask]
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

    def densify_and_split(self, grads, grad_threshold, extent, mask_blur, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

    def dy_densify_and_split(self, grads, grad_threshold, extent, mask_blur, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        # stds_t = self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1)
        # means_t = torch.zeros((stds_t.size(0), 1), device="cuda")
        # new_trbf_center = torch.normal(mean=means_t, std=stds_t) + self.model._trbf_center[selected_pts_mask].repeat(N, 1)
        # new_trbf_scale = self.model.scale_inverse_activation(self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_trbf_center = None
        new_trbf_scale = None

        # new_point_motion = self.model._point_motion[selected_pts_mask].repeat(N, 1)
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask].repeat(N, 1)
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask].repeat(N, 1)
        # new_color_motion = self.model.scale_inverse_activation(self.model.scale_activation(self.model._color_motion)[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

    def densify_and_prune(self, mask_blur, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        o_n_st_points = self.model.n_st_points
        if o_n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(grads, grad_threshold, extent, mask_blur[:o_n_st_points])

        if self.model.n_dy_points <= 100_000:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(dy_grads, grad_threshold, extent, mask_blur[o_n_st_points:])

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
        #     big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        #     #
        #     dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
        #     dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
        #     dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()


class SD_MSDensifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.imp_score_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.accum_area_max_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.imp_score_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)
        self.accum_area_max_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.mask_blur_st = torch.zeros(self.model.points.shape[0], device='cuda')
        self.mask_blur_dy = torch.zeros(self.model.dy_points.shape[0], device='cuda')

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def reinit_importance(self):
        self.imp_score_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.accum_area_max_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.imp_score_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)
        self.accum_area_max_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest",
            "trbf_center",
            "trbf_scale",
            "point_motion",
            "rotation_motion",
            "color_motion"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 new_point_motion=None, new_rotation_motion=None, new_color_motion=None
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest,
            "trbf_center": new_trbf_center,
            "trbf_scale": new_trbf_scale,
            "point_motion": new_point_motion,
            "rotation_motion": new_rotation_motion,
            "color_motion": new_color_motion
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        new_imp_score = self.imp_score_st[selected_pts_mask]
        new_accum_area_max = self.accum_area_max_st[selected_pts_mask]
        self.imp_score_st = torch.cat((self.imp_score_st, new_imp_score.clone()), dim=0)
        self.accum_area_max_st = torch.cat((self.accum_area_max_st, new_accum_area_max.clone()), dim=0)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]
        # new_trbf_center = self.model._trbf_center[selected_pts_mask]
        # new_trbf_scale = self.model._trbf_scale[selected_pts_mask]
        new_trbf_center = None
        new_trbf_scale = None
        # new_point_motion = self.model._point_motion[selected_pts_mask]
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask]
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask]
        new_color_motion = None

        new_imp_score = self.imp_score_dy[selected_pts_mask]
        new_accum_area_max = self.accum_area_max_dy[selected_pts_mask]
        self.imp_score_dy = torch.cat((self.imp_score_dy, new_imp_score.clone()), dim=0)
        self.accum_area_max_dy = torch.cat((self.accum_area_max_dy, new_accum_area_max.clone()), dim=0)

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

    def densify_and_split(self, mask_blur, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        new_imp_score = self.imp_score_st[selected_pts_mask].repeat(N)
        new_accum_area_max = self.accum_area_max_st[selected_pts_mask].repeat(N)
        self.imp_score_st = torch.cat((self.imp_score_st, new_imp_score.clone()), dim=0)
        self.accum_area_max_st = torch.cat((self.accum_area_max_st, new_accum_area_max.clone()), dim=0)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

        self.imp_score_st = self.imp_score_st[~prune_filter]
        self.accum_area_max_st = self.accum_area_max_st[~prune_filter]

    def dy_densify_and_split(self, mask_blur, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        # stds_t = self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1)
        # means_t = torch.zeros((stds_t.size(0), 1), device="cuda")
        # new_trbf_center = torch.normal(mean=means_t, std=stds_t) + self.model._trbf_center[selected_pts_mask].repeat(N, 1)
        # new_trbf_scale = self.model.scale_inverse_activation(self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_trbf_center = None
        new_trbf_scale = None

        # new_point_motion = self.model._point_motion[selected_pts_mask].repeat(N, 1)
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask].repeat(N, 1)
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask].repeat(N, 1)
        # new_color_motion = self.model.scale_inverse_activation(self.model.scale_activation(self.model._color_motion)[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_color_motion = None

        new_imp_score = self.imp_score_dy[selected_pts_mask].repeat(N)
        new_accum_area_max = self.accum_area_max_dy[selected_pts_mask].repeat(N)
        self.imp_score_dy = torch.cat((self.imp_score_dy, new_imp_score.clone()), dim=0)
        self.accum_area_max_dy = torch.cat((self.accum_area_max_dy, new_accum_area_max.clone()), dim=0)

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

        self.imp_score_dy = self.imp_score_dy[~prune_filter]
        self.accum_area_max_dy = self.accum_area_max_dy[~prune_filter]

    def densify_and_prune(self, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points

        if o_n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(self.mask_blur_st, grads, grad_threshold, extent)

        if n_dy_points <= 100_000:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(self.mask_blur_dy, dy_grads, grad_threshold, extent)

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
        #     big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        #     #
        #     dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
        #     dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
        #     dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)
        self.imp_score_st = self.imp_score_st[~prune_mask]
        self.accum_area_max_st = self.accum_area_max_st[~prune_mask]
        self.imp_score_dy = self.imp_score_dy[~dy_prune_mask]
        self.accum_area_max_dy = self.accum_area_max_dy[~dy_prune_mask]

        torch.cuda.empty_cache()

    def densify_and_prune_with_importance(self, mask_blur, imp_score, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points

        if o_n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(mask_blur[:o_n_st_points], grads, grad_threshold, extent)
        else:
            st_imp_score = imp_score[:o_n_st_points]
            prob = st_imp_score / st_imp_score.sum()
            prob = prob.cpu().numpy()
            factor = 0.9
            num_sampled = int(o_n_st_points * factor * ((prob != 0).sum() / prob.shape[0]))
            indices = np.random.choice(o_n_st_points, size=num_sampled, p=prob, replace=False)
            st_imp_mask = np.ones(o_n_st_points, dtype=bool)
            st_imp_mask[indices] = False
            st_imp_mask = torch.from_numpy(st_imp_mask).to('cuda')

        if n_dy_points <= 100_000:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(mask_blur[o_n_st_points:], dy_grads, grad_threshold, extent)
        else:
            dy_imp_score = imp_score[o_n_st_points:]
            prob = dy_imp_score / dy_imp_score.sum()
            prob = prob.cpu().numpy()
            factor = 0.9
            num_sampled = int(n_dy_points * factor * ((prob != 0).sum() / prob.shape[0]))
            indices = np.random.choice(n_dy_points, size=num_sampled, p=prob, replace=False)
            dy_imp_mask = np.ones(n_dy_points, dtype=bool)
            dy_imp_mask[indices] = False
            dy_imp_mask = torch.from_numpy(dy_imp_mask).to('cuda')

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()

        if o_n_st_points > 300_000:
            prune_mask = torch.logical_or(prune_mask, st_imp_mask)
        if n_dy_points > 100_000:
            dy_prune_mask = torch.logical_or(dy_prune_mask, dy_imp_mask)
        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def importance_prune(self, factor=0.8):
        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points
        self.imp_score_st[self.imp_score_st.isnan()] = 0.0
        self.imp_score_dy[self.imp_score_dy.isnan()] = 0.0

        st_imp_score = self.imp_score_st
        prob = st_imp_score / st_imp_score.sum()
        prob = prob.cpu().numpy()
        num_sampled = int(o_n_st_points * factor * ((prob != 0).sum() / prob.shape[0]))
        indices = np.random.choice(o_n_st_points, size=num_sampled, p=prob, replace=False)
        st_imp_mask = np.ones(o_n_st_points, dtype=bool)
        st_imp_mask[indices] = False
        st_imp_mask = torch.from_numpy(st_imp_mask).to('cuda')

        dy_imp_score = self.imp_score_dy
        prob = dy_imp_score / dy_imp_score.sum()
        prob = prob.cpu().numpy()
        num_sampled = int(n_dy_points * factor * ((prob != 0).sum() / prob.shape[0]))
        indices = np.random.choice(n_dy_points, size=num_sampled, p=prob, replace=False)
        dy_imp_mask = np.ones(n_dy_points, dtype=bool)
        dy_imp_mask[indices] = False
        dy_imp_mask = torch.from_numpy(dy_imp_mask).to('cuda')

        self.prune_st_points(st_imp_mask)
        self.prune_dy_points(dy_imp_mask)
        # self.imp_score_st = self.imp_score_st[~st_imp_mask]
        # self.accum_area_max_st = self.accum_area_max_st[~st_imp_mask]
        # self.imp_score_dy = self.imp_score_dy[~dy_imp_mask]
        # self.accum_area_max_dy = self.accum_area_max_dy[~dy_imp_mask]
        self.mask_blur_st = self.mask_blur_st[~st_imp_mask]
        self.mask_blur_dy = self.mask_blur_dy[~dy_imp_mask]

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.001):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()


class SD_MSDyDensifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        # self.imp_score_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        # self.accum_area_max_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.imp_score_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)
        self.accum_area_max_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.mask_blur_st = torch.zeros(self.model.points.shape[0], device='cuda')
        self.mask_blur_dy = torch.zeros(self.model.dy_points.shape[0], device='cuda')

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def reinit_importance(self):
        # self.imp_score_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        # self.accum_area_max_st = torch.zeros((self.model.points.shape[0]), device=self.model.device)
        self.imp_score_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)
        self.accum_area_max_dy = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest",
            "trbf_center",
            "trbf_scale",
            "point_motion",
            "rotation_motion",
            "color_motion"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 new_point_motion=None, new_rotation_motion=None, new_color_motion=None
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest,
            "trbf_center": new_trbf_center,
            "trbf_scale": new_trbf_scale,
            "point_motion": new_point_motion,
            "rotation_motion": new_rotation_motion,
            "color_motion": new_color_motion
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        # new_imp_score = self.imp_score_st[selected_pts_mask]
        # new_accum_area_max = self.accum_area_max_st[selected_pts_mask]
        # self.imp_score_st = torch.cat((self.imp_score_st, new_imp_score.clone()), dim=0)
        # self.accum_area_max_st = torch.cat((self.accum_area_max_st, new_accum_area_max.clone()), dim=0)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]
        # new_trbf_center = self.model._trbf_center[selected_pts_mask]
        # new_trbf_scale = self.model._trbf_scale[selected_pts_mask]
        new_trbf_center = None
        new_trbf_scale = None
        # new_point_motion = self.model._point_motion[selected_pts_mask]
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask]
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask]
        new_color_motion = None

        new_imp_score = self.imp_score_dy[selected_pts_mask]
        new_accum_area_max = self.accum_area_max_dy[selected_pts_mask]
        self.imp_score_dy = torch.cat((self.imp_score_dy, new_imp_score.clone()), dim=0)
        self.accum_area_max_dy = torch.cat((self.accum_area_max_dy, new_accum_area_max.clone()), dim=0)

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

    def densify_and_split(self, mask_blur, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        # new_imp_score = self.imp_score_st[selected_pts_mask].repeat(N)
        # new_accum_area_max = self.accum_area_max_st[selected_pts_mask].repeat(N)
        # self.imp_score_st = torch.cat((self.imp_score_st, new_imp_score.clone()), dim=0)
        # self.accum_area_max_st = torch.cat((self.accum_area_max_st, new_accum_area_max.clone()), dim=0)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

        # self.imp_score_st = self.imp_score_st[~prune_filter]
        # self.accum_area_max_st = self.accum_area_max_st[~prune_filter]

    def dy_densify_and_split(self, mask_blur, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        padded_mask = torch.zeros((n_init_points), dtype=torch.bool, device='cuda')
        padded_mask[:grads.shape[0]] = mask_blur
        selected_pts_mask = torch.logical_or(selected_pts_mask, padded_mask)

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        # stds_t = self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1)
        # means_t = torch.zeros((stds_t.size(0), 1), device="cuda")
        # new_trbf_center = torch.normal(mean=means_t, std=stds_t) + self.model._trbf_center[selected_pts_mask].repeat(N, 1)
        # new_trbf_scale = self.model.scale_inverse_activation(self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_trbf_center = None
        new_trbf_scale = None

        # new_point_motion = self.model._point_motion[selected_pts_mask].repeat(N, 1)
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask].repeat(N, 1)
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask].repeat(N, 1)
        # new_color_motion = self.model.scale_inverse_activation(self.model.scale_activation(self.model._color_motion)[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_color_motion = None

        new_imp_score = self.imp_score_dy[selected_pts_mask].repeat(N)
        new_accum_area_max = self.accum_area_max_dy[selected_pts_mask].repeat(N)
        self.imp_score_dy = torch.cat((self.imp_score_dy, new_imp_score.clone()), dim=0)
        self.accum_area_max_dy = torch.cat((self.accum_area_max_dy, new_accum_area_max.clone()), dim=0)

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

        self.imp_score_dy = self.imp_score_dy[~prune_filter]
        self.accum_area_max_dy = self.accum_area_max_dy[~prune_filter]

    def densify_and_prune(self, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points

        if o_n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(self.mask_blur_st, grads, grad_threshold, extent)

        if n_dy_points <= 100_000:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(self.mask_blur_dy, dy_grads, grad_threshold, extent)

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
        #     big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        #     #
        #     dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
        #     dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
        #     dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)
        # self.imp_score_st = self.imp_score_st[~prune_mask]
        # self.accum_area_max_st = self.accum_area_max_st[~prune_mask]
        self.imp_score_dy = self.imp_score_dy[~dy_prune_mask]
        self.accum_area_max_dy = self.accum_area_max_dy[~dy_prune_mask]

        torch.cuda.empty_cache()

    def densify_and_prune_with_importance(self, mask_blur, imp_score, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points

        if o_n_st_points <= 300_000:
            grads = self.points_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            self.densify_and_clone(grads, grad_threshold, extent)
            self.densify_and_split(mask_blur[:o_n_st_points], grads, grad_threshold, extent)
        else:
            st_imp_score = imp_score[:o_n_st_points]
            prob = st_imp_score / st_imp_score.sum()
            prob = prob.cpu().numpy()
            factor = 0.9
            num_sampled = int(o_n_st_points * factor * ((prob != 0).sum() / prob.shape[0]))
            indices = np.random.choice(o_n_st_points, size=num_sampled, p=prob, replace=False)
            st_imp_mask = np.ones(o_n_st_points, dtype=bool)
            st_imp_mask[indices] = False
            st_imp_mask = torch.from_numpy(st_imp_mask).to('cuda')

        if n_dy_points <= 100_000:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(mask_blur[o_n_st_points:], dy_grads, grad_threshold, extent)
        else:
            dy_imp_score = imp_score[o_n_st_points:]
            prob = dy_imp_score / dy_imp_score.sum()
            prob = prob.cpu().numpy()
            factor = 0.9
            num_sampled = int(n_dy_points * factor * ((prob != 0).sum() / prob.shape[0]))
            indices = np.random.choice(n_dy_points, size=num_sampled, p=prob, replace=False)
            dy_imp_mask = np.ones(n_dy_points, dtype=bool)
            dy_imp_mask[indices] = False
            dy_imp_mask = torch.from_numpy(dy_imp_mask).to('cuda')

        prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()

        if o_n_st_points > 300_000:
            prune_mask = torch.logical_or(prune_mask, st_imp_mask)
        if n_dy_points > 100_000:
            dy_prune_mask = torch.logical_or(dy_prune_mask, dy_imp_mask)
        self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def importance_prune(self, factor=0.8):
        o_n_st_points = self.model.n_st_points
        n_dy_points = self.model.n_dy_points
        # self.imp_score_st[self.imp_score_st.isnan()] = 0.0
        self.imp_score_dy[self.imp_score_dy.isnan()] = 0.0

        # st_imp_score = self.imp_score_st
        # prob = st_imp_score / st_imp_score.sum()
        # prob = prob.cpu().numpy()
        # num_sampled = int(o_n_st_points * factor * ((prob != 0).sum() / prob.shape[0]))
        # indices = np.random.choice(o_n_st_points, size=num_sampled, p=prob, replace=False)
        # st_imp_mask = np.ones(o_n_st_points, dtype=bool)
        # st_imp_mask[indices] = False
        # st_imp_mask = torch.from_numpy(st_imp_mask).to('cuda')

        dy_imp_score = self.imp_score_dy
        prob = dy_imp_score / dy_imp_score.sum()
        prob = prob.cpu().numpy()
        num_sampled = int(n_dy_points * factor * ((prob != 0).sum() / prob.shape[0]))
        indices = np.random.choice(n_dy_points, size=num_sampled, p=prob, replace=False)
        dy_imp_mask = np.ones(n_dy_points, dtype=bool)
        dy_imp_mask[indices] = False
        dy_imp_mask = torch.from_numpy(dy_imp_mask).to('cuda')

        # self.prune_st_points(st_imp_mask)
        self.prune_dy_points(dy_imp_mask)
        # self.imp_score_st = self.imp_score_st[~st_imp_mask]
        # self.accum_area_max_st = self.accum_area_max_st[~st_imp_mask]
        # self.imp_score_dy = self.imp_score_dy[~dy_imp_mask]
        # self.accum_area_max_dy = self.accum_area_max_dy[~dy_imp_mask]
        # self.mask_blur_st = self.mask_blur_st[~st_imp_mask]
        self.mask_blur_dy = self.mask_blur_dy[~dy_imp_mask]

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.001):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()


class SD_Stage2Densifier():
    """Wrapper of the densification functions used for Gaussian Splatting and SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            sugar_model: SuGaR,
            sugar_optimizer,
            grad_threshold=0.0002,
            min_opacity: float = 0.005,
            max_screen_size: int = 20,
            scene_extent: float = None,
            percent_dense: float = 0.01,
    ) -> None:
        pass

        self.model = sugar_model
        self.optimizer = sugar_optimizer.optimizer

        # self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        # self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        # self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        if scene_extent is None:
            self.scene_extent = sugar_model.get_cameras_spatial_extent()
        else:
            self.scene_extent = scene_extent
        self.percent_dense = percent_dense

    def _prune_optimizer(self, mask, learnable_list):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in learnable_list:
                if len(group["params"]) == 1:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state is not None:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                        del self.optimizer.state[group['params'][0]]
                        group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                        self.optimizer.state[group['params'][0]] = stored_state

                        optimizable_tensors[group["name"]] = group["params"][0]
                    else:
                        group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                        optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_st_points(self, mask):
        learnable_list = [
            "points",
            "all_densities",
            "scales",
            "quaternions",
            "features_dc",
            "features_rest"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = self.points_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def prune_dy_points(self, mask):
        learnable_list = [
            "dy_points",
            "dy_all_densities",
            "dy_scales",
            "dy_quaternions",
            "dy_features_dc",
            "dy_features_rest",
            "trbf_center",
            "trbf_scale",
            "point_motion",
            "rotation_motion",
            "color_motion"
        ]

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask, learnable_list)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = self.dy_points_gradient_accum[valid_points_mask]
        self.dy_denom = self.dy_denom[valid_points_mask]
        self.dy_max_radii2D = self.dy_max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] in tensors_dict:
                assert len(group["params"]) == 1

                extension_tensor = tensors_dict[group["name"]]
                stored_state = self.optimizer.state.get(group['params'][0], None)
                dim_to_cat = 0

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)
                    stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=dim_to_cat)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat((group["params"][0], extension_tensor), dim=dim_to_cat).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_points,
                              new_densities, new_scales, new_quaternions,
                              new_features_dc=None, new_features_rest=None,
                              new_trbf_center=None, new_trbf_scale=None,
                              ):
        tensors_dict = {
            "points": new_points,
            "all_densities": new_densities,
            "scales": new_scales,
            "quaternions": new_quaternions,
            "features_dc": new_features_dc,
            "features_rest": new_features_rest,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._points = optimizable_tensors["points"]
        self.model.all_densities = optimizable_tensors["all_densities"]
        self.model._scales = optimizable_tensors["scales"]
        self.model._quaternions = optimizable_tensors["quaternions"]
        self.model._features_dc = optimizable_tensors["features_dc"]
        self.model._features_rest = optimizable_tensors["features_rest"]

        self.points_gradient_accum = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.denom = torch.zeros((self.model.points.shape[0], 1), device=self.model.device)
        self.max_radii2D = torch.zeros((self.model.points.shape[0]), device=self.model.device)

    def dy_densification_postfix(self, new_points,
                                 new_densities, new_scales, new_quaternions,
                                 new_features_dc=None, new_features_rest=None,
                                 new_trbf_center=None, new_trbf_scale=None,
                                 new_point_motion=None, new_rotation_motion=None, new_color_motion=None
                                 ):
        tensors_dict = {
            "dy_points": new_points,
            "dy_all_densities": new_densities,
            "dy_scales": new_scales,
            "dy_quaternions": new_quaternions,
            "dy_features_dc": new_features_dc,
            "dy_features_rest": new_features_rest,
            "trbf_center": new_trbf_center,
            "trbf_scale": new_trbf_scale,
            "point_motion": new_point_motion,
            "rotation_motion": new_rotation_motion,
            "color_motion": new_color_motion
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)

        self.model._dy_points = optimizable_tensors["dy_points"]
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]
        self.model._dy_scales = optimizable_tensors["dy_scales"]
        self.model._dy_quaternions = optimizable_tensors["dy_quaternions"]
        self.model._dy_features_dc = optimizable_tensors["dy_features_dc"]
        self.model._dy_features_rest = optimizable_tensors["dy_features_rest"]
        if "trbf_center" in optimizable_tensors.keys():
            self.model._trbf_center = optimizable_tensors["trbf_center"]
        if "trbf_scale" in optimizable_tensors.keys():
            self.model._trbf_scale = optimizable_tensors["trbf_scale"]
        if "point_motion" in optimizable_tensors.keys():
            self.model._point_motion = optimizable_tensors["point_motion"]
        if "rotation_motion" in optimizable_tensors.keys():
            self.model._rotation_motion = optimizable_tensors["rotation_motion"]
        if "color_motion" in optimizable_tensors.keys():
            self.model._color_motion = optimizable_tensors["color_motion"]

        self.dy_points_gradient_accum = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_denom = torch.zeros((self.model.dy_points.shape[0], 1), device=self.model.device)
        self.dy_max_radii2D = torch.zeros((self.model.dy_points.shape[0]), device=self.model.device)

    def densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._points[selected_pts_mask]
        new_densities = self.model.all_densities[selected_pts_mask]
        new_scales = self.model._scales[selected_pts_mask]
        new_quaternions = self.model._quaternions[selected_pts_mask]
        new_features_dc = self.model._features_dc[selected_pts_mask]
        new_features_rest = self.model._features_rest[selected_pts_mask]

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

    def dy_densify_and_clone(self, grads, grad_threshold, extent):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        # Extract points that satisfy the gradient condition
        grads = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.model.dy_scaling, dim=1).values <= self.percent_dense * extent)

        new_points = self.model._dy_points[selected_pts_mask]
        new_densities = self.model._dy_densities[selected_pts_mask]
        new_scales = self.model._dy_scales[selected_pts_mask]
        new_quaternions = self.model._dy_quaternions[selected_pts_mask]
        new_features_dc = self.model._dy_features_dc[selected_pts_mask]
        new_features_rest = self.model._dy_features_rest[selected_pts_mask]
        # new_trbf_center = self.model._trbf_center[selected_pts_mask]
        # new_trbf_scale = self.model._trbf_scale[selected_pts_mask]
        new_trbf_center = None
        new_trbf_scale = None
        # new_point_motion = self.model._point_motion[selected_pts_mask]
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask]
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask]
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

    def densify_and_split(self, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model.all_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._features_rest[selected_pts_mask].repeat(N, 1, 1)

        self.densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_st_points(prune_filter)

    def dy_densify_and_split(self, grads, grad_threshold, extent, N=2):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        extent = self.scene_extent if extent is None else extent

        n_init_points = self.model._dy_points.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.model.dy_scaling, dim=1).values > self.percent_dense * extent
        )

        stds = self.model.dy_scaling[selected_pts_mask].repeat(N, 1)
        # stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros((stds.size(0), 3), device="cuda")

        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self.model.dy_quaternions[selected_pts_mask]).repeat(N, 1, 1)

        new_points = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.model.dy_points[selected_pts_mask].repeat(N, 1)
        new_scales = self.model.scale_inverse_activation(self.model.dy_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_quaternions = self.model._dy_quaternions[selected_pts_mask].repeat(N, 1)
        new_densities = self.model._dy_densities[selected_pts_mask].repeat(N, 1)
        new_features_dc = self.model._dy_features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self.model._dy_features_rest[selected_pts_mask].repeat(N, 1, 1)

        # stds_t = self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1)
        # means_t = torch.zeros((stds_t.size(0), 1), device="cuda")
        # new_trbf_center = torch.normal(mean=means_t, std=stds_t) + self.model._trbf_center[selected_pts_mask].repeat(N, 1)
        # new_trbf_scale = self.model.scale_inverse_activation(self.model.get_trbf_scale[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_trbf_center = None
        new_trbf_scale = None

        # new_point_motion = self.model._point_motion[selected_pts_mask].repeat(N, 1)
        new_point_motion = None
        # new_rotation_motion = self.model._rotation_motion[selected_pts_mask].repeat(N, 1)
        new_rotation_motion = None
        # new_color_motion = self.model._color_motion[selected_pts_mask].repeat(N, 1)
        # new_color_motion = self.model.scale_inverse_activation(self.model.scale_activation(self.model._color_motion)[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_color_motion = None

        self.dy_densification_postfix(
            new_points=new_points,
            new_densities=new_densities,
            new_scales=new_scales,
            new_quaternions=new_quaternions,
            new_features_dc=new_features_dc,
            new_features_rest=new_features_rest,
            new_trbf_center=new_trbf_center,
            new_trbf_scale=new_trbf_scale,
            new_point_motion=new_point_motion,
            new_rotation_motion=new_rotation_motion,
            new_color_motion=new_color_motion,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=self.model.device, dtype=bool)))
        self.prune_dy_points(prune_filter)

    def densify_and_prune(self, dy_num_thre, grad_threshold: float = None, min_opacity: float = None, extent: float = None):
        grad_threshold = self.grad_threshold if grad_threshold is None else grad_threshold
        min_opacity = self.min_opacity if min_opacity is None else min_opacity
        extent = self.scene_extent if extent is None else extent

        # if self.model.n_st_points <= 300_000:
        #     grads = self.points_gradient_accum / self.denom
        #     grads[grads.isnan()] = 0.0
        #     self.densify_and_clone(grads, grad_threshold, extent)
        #     self.densify_and_split(grads, grad_threshold, extent)

        if self.model.n_dy_points <= dy_num_thre:
            dy_grads = self.dy_points_gradient_accum / self.dy_denom
            dy_grads[dy_grads.isnan()] = 0.0
            self.dy_densify_and_clone(dy_grads, grad_threshold, extent)
            self.dy_densify_and_split(dy_grads, grad_threshold, extent)

        # prune_mask = (self.model.strengths < min_opacity).squeeze()
        dy_prune_mask = (self.model.dy_opacity < min_opacity).squeeze()
        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size  # it doesn't seem to be working
        #     big_points_ws = self.model.scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        #     #
        #     dy_big_points_vs = self.dy_max_radii2D > max_screen_size  # it doesn't seem to be working
        #     dy_big_points_ws = self.model.dy_scaling.max(dim=1).values > 0.1 * extent
        #     dy_prune_mask = torch.logical_or(torch.logical_or(dy_prune_mask, dy_big_points_vs), dy_big_points_ws)

        # self.prune_st_points(prune_mask)
        self.prune_dy_points(dy_prune_mask)

        torch.cuda.empty_cache()

    def update_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[:self.model.n_st_points]
        self.points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                    keepdim=True)

        # Counts number of updates for each point
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats(self, viewspace_point_tensor, radii, visibility_filter):
        # Updates maximum observed 2D radii of all gaussians
        self.dy_max_radii2D[visibility_filter] = torch.max(self.dy_max_radii2D[visibility_filter], radii[visibility_filter])

        # Accumulate gradient magnitudes of all points
        viewspace_point_grad = viewspace_point_tensor.grad[self.model.n_st_points:]
        self.dy_points_gradient_accum[visibility_filter] += torch.norm(viewspace_point_grad[visibility_filter, :2], dim=-1,
                                                                       keepdim=True)

        # Counts number of updates for each point
        self.dy_denom[visibility_filter] += 1

    def update_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.denom[visibility_filter] += 1

    def update_dy_densification_stats_grad(self, viewspace_point_grad, visibility_filter):
        self.dy_points_gradient_accum[visibility_filter] += viewspace_point_grad[visibility_filter]
        self.dy_denom[visibility_filter] += 1

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def reset_st_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.strengths, torch.ones_like(self.model.all_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def reset_dy_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.model.dy_opacity, torch.ones_like(self.model._dy_densities.view(-1, 1)) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def progressive_decrease_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.strengths - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "all_densities")
        self.model.all_densities = optimizable_tensors["all_densities"]

    def progressive_decrease_dy_opacity(self, value=0.0005):
        opacities_new = inverse_sigmoid((self.model.dy_opacity - value).clamp(min=0.0001))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "dy_all_densities")
        self.model._dy_densities = optimizable_tensors["dy_all_densities"]

    def prune_st_opacity(self, threshold):
        return (self.model.strengths < threshold).squeeze()

    def prune_dy_opacity(self, threshold):
        return (self.model.dy_opacity < threshold).squeeze()
