import torch
import numpy as np
from edgegaussian_utils.general_utils import get_expon_lr_func
from .decouple_gaussian_model import SuGaR


class OptimizationParams():
    def __init__(self,
                 # iterations: int = 30_000,
                 # position_lr_init: float = 0.00016,
                 # position_lr_final: float = 0.0000016,
                 # position_lr_delay_mult: float = 0.01,
                 # position_lr_max_steps: int = 30_000,
                 # feature_lr: float = 0.0025,
                 # opacity_lr: float = 0.05,
                 # scaling_lr: float = 0.005,
                 # rotation_lr: float = 0.001,
                 # position_t_lr_init: float = -1,
                 args
                 ):
        # Basic Gaussian Splatting
        self.iterations = args.iterations
        self.position_lr_init = args.position_lr_init
        self.position_lr_final = args.position_lr_final
        self.position_lr_delay_mult = args.position_lr_delay_mult
        self.position_lr_max_steps = args.position_lr_max_steps
        self.feature_lr = args.feature_lr
        self.opacity_lr = args.opacity_lr
        self.scaling_lr = args.scaling_lr
        self.rotation_lr = args.rotation_lr

        # 1D time feature
        self.trbfc_lr = args.position_t_lr_init  # 0.0001
        self.trbfs_lr = -1  # 0.03
        self.trbfslinit = 0.0  #
        self.rgb_lr = 0.005
        self.deformation_lr = 0.001

    def __str__(self):
        return f"""OptimizationParams(
            iterations={self.iterations},
            position_lr_init={self.position_lr_init},
            position_lr_final={self.position_lr_final},
            position_lr_delay_mult={self.position_lr_delay_mult},
            position_lr_max_steps={self.position_lr_max_steps},
            feature_lr={self.feature_lr},
            opacity_lr={self.opacity_lr},
            scaling_lr={self.scaling_lr},
            rotation_lr={self.rotation_lr},
            trbfc_lr={self.trbfc_lr},
            trbfs_lr={self.trbfs_lr},
            rgb_lr={self.rgb_lr},
            )"""


class PNDGaussianOptimizer():
    """Wrapper of the Adam optimizer used for SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            model: SuGaR,
            opt: OptimizationParams = None,
            spatial_lr_scale: float = None,
    ) -> None:

        self.current_iteration = 0
        self.num_iterations = opt.iterations

        if opt is None:
            opt = OptimizationParams()

        opt.grid_lr_init = 0.0016
        opt.grid_lr_final = 0.00016

        if spatial_lr_scale is None:
            spatial_lr_scale = model.get_cameras_spatial_extent()
        self.spatial_lr_scale = spatial_lr_scale

        l = []

        l += [{'params': [model._dy_points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "dy_points"},
              {'params': [model._points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "points"}]
        l = l + [
            {'params': [model._dy_features_dc], 'lr': opt.feature_lr, "name": "dy_features_dc"},
            {'params': [model._dy_features_rest], 'lr': opt.feature_lr / 20.0, "name": "dy_features_rest"},
            {'params': [model._features_dc], 'lr': opt.feature_lr, "name": "features_dc"},
            {'params': [model._features_rest], 'lr': opt.feature_lr / 20.0, "name": "features_rest"},
        ]
        l = l + [
            {'params': [model._dy_densities], 'lr': opt.opacity_lr, "name": "dy_all_densities"},
            {'params': [model.all_densities], 'lr': opt.opacity_lr, "name": "all_densities"},
        ]
        l = l + [{'params': [model._dy_scales], 'lr': opt.scaling_lr, "name": "dy_scales"},
                 {'params': [model._scales], 'lr': opt.scaling_lr, "name": "scales"}]
        l = l + [{'params': [model._dy_quaternions], 'lr': opt.rotation_lr, "name": "dy_quaternions"},
                 {'params': [model._quaternions], 'lr': opt.rotation_lr, "name": "quaternions"}]

        if hasattr(model, 'rgbdecoder'):
            # l = l + [
            #     {'params': list(model.rgbdecoder.encoder.parameters()), 'lr': opt.rgb_lr, 'name': 'color1'},
            #     {'params': list(model.rgbdecoder.sh_net.parameters()), 'lr': opt.feature_lr, 'name': 'color6'},
            # ]
            l = l + [
                {'params': list(model.rgbdecoder.deformation.get_mlp_parameters()), 'lr': opt.position_lr_init * spatial_lr_scale,
                 "name": "stcolor"},
                {'params': list(model.rgbdecoder.deformation.get_grid_parameters()), 'lr': opt.grid_lr_init * spatial_lr_scale,
                 "name": "stgrid"},
            ]

        if hasattr(model.dy_gs_predictor, 'encoder'):
            factor = 1.0
            # for i in model.pos_pred.encoder_dict.keys():
            #     l.append({'params': list(model.pos_pred.encoder_dict[i].parameters()), 'lr': opt.rgb_lr * factor, 'name': f'encoder{i}'})
            l = l + [{'params': list(model.dy_gs_predictor.encoder.parameters()), 'lr': opt.rgb_lr * factor, 'name': 'deformation1'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.pos_net.parameters()), 'lr': opt.rgb_lr * factor, 'name': 'deformation2'},]
            if hasattr(model.dy_gs_predictor, 'rotation_net'):
                l += [{'params': list(model.dy_gs_predictor.rotation_net.parameters()), 'lr': opt.rotation_lr, 'name': 'deformation3'},]
            if hasattr(model.dy_gs_predictor, 'scale_net'):
                l += [{'params': list(model.dy_gs_predictor.scale_net.parameters()), 'lr': opt.scaling_lr, 'name': 'deformation4'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.opacity_net.parameters()), 'lr': opt.opacity_lr, 'name': 'deformation5'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.sh_net.parameters()), 'lr': opt.feature_lr, 'name': 'deformation6'},]

        if hasattr(model.dy_gs_predictor, 'deformation'):
            l = l + [
                {'params': list(model.dy_gs_predictor.deformation.get_mlp_parameters()), 'lr': opt.position_lr_init * spatial_lr_scale,
                 "name": "deformation"},
                {'params': list(model.dy_gs_predictor.deformation.get_grid_parameters()), 'lr': opt.grid_lr_init * spatial_lr_scale,
                 "name": "grid"},
            ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.position_sheduler_func = get_expon_lr_func(
            lr_init=opt.position_lr_init * spatial_lr_scale,
            lr_final=opt.position_lr_final * spatial_lr_scale,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        # self.deformation_sheduler_func = get_expon_lr_func(
        #     lr_init=opt.rgb_lr * factor,
        #     lr_final=opt.rgb_lr * factor * 0.1,
        #     lr_delay_mult=opt.position_lr_delay_mult,
        #     max_steps=opt.position_lr_max_steps
        # )
        self.grid_scheduler_args = get_expon_lr_func(lr_init=opt.grid_lr_init * spatial_lr_scale,
                                                     lr_final=opt.grid_lr_final * spatial_lr_scale,
                                                     lr_delay_mult=opt.position_lr_delay_mult,
                                                     max_steps=opt.position_lr_max_steps)

    def step(self):
        self.optimizer.step()
        self.current_iteration += 1

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def update_learning_rate(self, iteration: int = None):
        if iteration is None:
            iteration = self.current_iteration
        lr = 0.
        for param_group in self.optimizer.param_groups:
            # if param_group["name"] in ["deformation1", "deformation2", "deformation3", "deformation4", "deformation5", "deformation6"]:
            #     lr = self.deformation_sheduler_func(iteration)
            #     param_group['lr'] = lr
            if param_group["name"] in ["dy_points", "points", "trbf_center", "point_motion"]:
                lr = self.position_sheduler_func(iteration)
                param_group['lr'] = lr
            if "grid" in param_group["name"]:
                lr = self.grid_scheduler_args(iteration)
                param_group['lr'] = lr
        return lr

    def add_param_group(self, new_param_group):
        self.optimizer.add_param_group(new_param_group)

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)


class Refined_PNDGaussianOptimizer():
    """Wrapper of the Adam optimizer used for SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            model: SuGaR,
            opt: OptimizationParams = None,
            spatial_lr_scale: float = None,
    ) -> None:

        self.current_iteration = 0
        self.num_iterations = opt.iterations

        if opt is None:
            opt = OptimizationParams()

        opt.grid_lr_init = 0.0016
        opt.grid_lr_final = 0.00016

        if spatial_lr_scale is None:
            spatial_lr_scale = model.get_cameras_spatial_extent()
        self.spatial_lr_scale = spatial_lr_scale

        l = []

        l += [{'params': [model._dy_points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "dy_points"},
              {'params': [model._points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "points"}]
        l = l + [
            {'params': [model._dy_features_dc], 'lr': opt.feature_lr, "name": "dy_features_dc"},
            {'params': [model._dy_features_rest], 'lr': opt.feature_lr / 20.0, "name": "dy_features_rest"},
            {'params': [model._features_dc], 'lr': opt.feature_lr, "name": "features_dc"},
            {'params': [model._features_rest], 'lr': opt.feature_lr / 20.0, "name": "features_rest"},
        ]
        l = l + [
            {'params': [model._dy_densities], 'lr': opt.opacity_lr, "name": "dy_all_densities"},
        ]
        l = l + [{'params': [model._dy_scales], 'lr': opt.scaling_lr, "name": "dy_scales"},
                 {'params': [model._scales], 'lr': opt.scaling_lr, "name": "scales"}]
        l = l + [{'params': [model._dy_quaternions], 'lr': opt.rotation_lr, "name": "dy_quaternions"},
                 {'params': [model._quaternions], 'lr': opt.rotation_lr, "name": "quaternions"}]

        if hasattr(model, 'pos_pred'):
            l = l + [
                {'params': list(model.pos_pred.encoder.parameters()), 'lr': opt.rgb_lr*0.1, 'name': 'pos1'},
                {'params': list(model.pos_pred.feature_net.parameters()), 'lr': opt.rgb_lr*0.1, 'name': 'pos2'},
            ]

        # INGP
        # if hasattr(model.color_field, 'encoder'):
        #     l = l + [
        #         {'params': list(model.color_field.encoder.parameters()), 'lr': opt.grid_lr_init, 'name': 'color11'},
        #         {'params': list(model.color_field.albedo_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color12'},
        #     ]
        # if hasattr(model.color_field, 'gaussian_decoder'):
        #     l = l + [
        #         {'params': list(model.color_field.gaussian_decoder.parameters()), 'lr': opt.grid_lr_init, 'name': 'color21'},
        #         {'params': list(model.color_field.specular_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color22'},
        #     ]

        # HexPlane
        l = l + [
            {'params': list(model.color_field.hex_encoder.get_grid_parameters()), 'lr': opt.grid_lr_init, 'name': 'color10'},
            {'params': list(model.color_field.hex_encoder.get_mlp_parameters()), 'lr': opt.grid_lr_init, 'name': 'color11'},
            {'params': list(model.color_field.albedo_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color12'},
            {'params': list(model.color_field.specular_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color21'},
        ]

        # K-Planes
        # if hasattr(model.color_field, 'deformation'):
        #     l = l + [
        #         {'params': list(model.color_field.deformation.get_mlp_parameters()), 'lr': opt.grid_lr_init,
        #          "name": "deformation"},
        #         {'params': list(model.color_field.deformation.get_grid_parameters()), 'lr': 0.1,
        #          "name": "grid"},
        #     ]

        if hasattr(model.dy_gs_predictor, 'encoder'):
            factor = 1.0
            l = l + [{'params': list(model.dy_gs_predictor.encoder.parameters()), 'lr': opt.rgb_lr * factor, 'name': 'deformation1'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.pos_net.parameters()), 'lr': opt.rgb_lr * factor, 'name': 'deformation2'},]
            if hasattr(model.dy_gs_predictor, 'rotation_net'):
                l += [{'params': list(model.dy_gs_predictor.rotation_net.parameters()), 'lr': opt.rotation_lr, 'name': 'deformation3'},]
            if hasattr(model.dy_gs_predictor, 'scale_net'):
                l += [{'params': list(model.dy_gs_predictor.scale_net.parameters()), 'lr': opt.scaling_lr, 'name': 'deformation4'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.opacity_net.parameters()), 'lr': opt.opacity_lr, 'name': 'deformation5'},]
            if hasattr(model.dy_gs_predictor, 'pos_net'):
                l += [{'params': list(model.dy_gs_predictor.sh_net.parameters()), 'lr': opt.feature_lr, 'name': 'deformation6'},]

        if hasattr(model.dy_gs_predictor, 'deformation'):
            l = l + [
                {'params': list(model.dy_gs_predictor.deformation.get_mlp_parameters()), 'lr': opt.position_lr_init * spatial_lr_scale,
                 "name": "deformation"},
                {'params': list(model.dy_gs_predictor.deformation.get_grid_parameters()), 'lr': opt.grid_lr_init * spatial_lr_scale,
                 "name": "grid"},
            ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.position_sheduler_func = get_expon_lr_func(
            lr_init=opt.position_lr_init * spatial_lr_scale,
            lr_final=opt.position_lr_final * spatial_lr_scale,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.pos_sheduler_func = get_expon_lr_func(
            lr_init=opt.rgb_lr * 0.1,
            lr_final=opt.rgb_lr * 0.1 * 0.1,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.color_sheduler_func = get_expon_lr_func(
            lr_init=opt.grid_lr_init*10,
            lr_final=opt.grid_lr_init* 10 * 0.1,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.grid_scheduler_func = get_expon_lr_func(lr_init=opt.grid_lr_init * spatial_lr_scale,
                                                     lr_final=opt.grid_lr_final * spatial_lr_scale,
                                                     lr_delay_mult=opt.position_lr_delay_mult,
                                                     max_steps=opt.position_lr_max_steps)

    def step(self):
        self.optimizer.step()
        self.current_iteration += 1

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def update_learning_rate(self, iteration: int = None):
        if iteration is None:
            iteration = self.current_iteration
        lr = 0.
        for param_group in self.optimizer.param_groups:
            # if param_group["name"] in ["deformation1", "deformation2", "deformation3", "deformation4", "deformation5", "deformation6"]:
            #     lr = self.deformation_sheduler_func(iteration)
            #     param_group['lr'] = lr
            if param_group["name"] in ["dy_points", "points", "trbf_center", "point_motion"]:
                lr = self.position_sheduler_func(iteration)
                param_group['lr'] = lr
            if "grid" in param_group["name"]:
                lr = self.grid_scheduler_func(iteration)
                param_group['lr'] = lr
            if "color" in param_group["name"]:
                lr = self.color_sheduler_func(iteration)
                param_group['lr'] = lr
            if "pos" in param_group["name"]:
                lr = self.pos_sheduler_func(iteration)
                param_group['lr'] = lr
        return lr

    def add_param_group(self, new_param_group):
        self.optimizer.add_param_group(new_param_group)

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)


class FRefined_PNDGaussianOptimizer():
    """Wrapper of the Adam optimizer used for SuGaR optimization.
    Largely inspired by the original implementation of the 3D Gaussian Splatting paper:
    https://github.com/graphdeco-inria/gaussian-splatting
    """

    def __init__(
            self,
            model: SuGaR,
            opt: OptimizationParams = None,
            spatial_lr_scale: float = None,
    ) -> None:

        self.current_iteration = 0
        self.num_iterations = opt.iterations

        if opt is None:
            opt = OptimizationParams()

        opt.grid_lr_init = 0.0016
        opt.grid_lr_final = 0.00016

        if spatial_lr_scale is None:
            spatial_lr_scale = model.get_cameras_spatial_extent()
        self.spatial_lr_scale = spatial_lr_scale

        l = []

        l += [{'params': [model._dy_points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "dy_points"},
              {'params': [model._points], 'lr': opt.position_lr_init * spatial_lr_scale, "name": "points"}]
        l = l + [
            {'params': [model._dy_features_dc], 'lr': opt.feature_lr, "name": "dy_features_dc"},
            {'params': [model._dy_features_rest], 'lr': opt.feature_lr / 20.0, "name": "dy_features_rest"},
            {'params': [model._features_dc], 'lr': opt.feature_lr, "name": "features_dc"},
            {'params': [model._features_rest], 'lr': opt.feature_lr / 20.0, "name": "features_rest"},
        ]
        l = l + [
            {'params': [model._dy_densities], 'lr': opt.opacity_lr, "name": "dy_all_densities"},
        ]
        l = l + [{'params': [model._dy_scales], 'lr': opt.scaling_lr, "name": "dy_scales"},
                 {'params': [model._scales], 'lr': opt.scaling_lr, "name": "scales"}]
        l = l + [{'params': [model._dy_quaternions], 'lr': opt.rotation_lr, "name": "dy_quaternions"},
                 {'params': [model._quaternions], 'lr': opt.rotation_lr, "name": "quaternions"}]

        if hasattr(model, 'pos_pred'):
            l = l + [
                {'params': list(model.pos_pred.encoder.parameters()), 'lr': opt.rgb_lr * 0.1, 'name': 'pos1'},
                {'params': list(model.pos_pred.feature_net.parameters()), 'lr': opt.rgb_lr * 0.1, 'name': 'pos2'},
            ]

        # INGP
        if hasattr(model.color_field, 'encoder'):
            l = l + [
                {'params': list(model.color_field.encoder.parameters()), 'lr': opt.grid_lr_init, 'name': 'color11'},
                {'params': list(model.color_field.albedo_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color12'},
            ]
        if hasattr(model.color_field, 'gaussian_decoder'):
            l = l + [
                {'params': list(model.color_field.gaussian_decoder.parameters()), 'lr': opt.grid_lr_init, 'name': 'color21'},
                {'params': list(model.color_field.specular_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color22'},
            ]

        # HexPlane
        # l = l + [
        #     {'params': list(model.color_field.hex_encoder.get_grid_parameters()), 'lr': opt.grid_lr_init, 'name': 'color10'},
        #     {'params': list(model.color_field.hex_encoder.get_mlp_parameters()), 'lr': opt.grid_lr_init, 'name': 'color11'},
        #     {'params': list(model.color_field.albedo_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color12'},
        #     {'params': list(model.color_field.specular_net.parameters()), 'lr': opt.grid_lr_init, 'name': 'color21'},
        # ]

        # K-Planes
        # if hasattr(model.color_field, 'deformation'):
        #     l = l + [
        #         {'params': list(model.color_field.deformation.get_mlp_parameters()), 'lr': opt.grid_lr_init,
        #          "name": "deformation"},
        #         {'params': list(model.color_field.deformation.get_grid_parameters()), 'lr': 0.1,
        #          "name": "grid"},
        #     ]

        if hasattr(model.dy_gs_predictor, 'deformation'):
            l = l + [
                {'params': list(model.dy_gs_predictor.deformation.get_mlp_parameters()), 'lr': opt.position_lr_init * spatial_lr_scale,
                 "name": "deformation"},
                {'params': list(model.dy_gs_predictor.deformation.get_grid_parameters()), 'lr': opt.grid_lr_init * spatial_lr_scale,
                 "name": "grid"},
            ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.position_sheduler_func = get_expon_lr_func(
            lr_init=opt.position_lr_init * spatial_lr_scale,
            lr_final=opt.position_lr_final * spatial_lr_scale,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.pos_sheduler_func = get_expon_lr_func(
            lr_init=opt.rgb_lr * 0.1,
            lr_final=opt.rgb_lr * 0.1 * 0.1,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.color_sheduler_func = get_expon_lr_func(
            lr_init=opt.grid_lr_init * 10,
            lr_final=opt.grid_lr_init * 10 * 0.1,
            lr_delay_mult=opt.position_lr_delay_mult,
            max_steps=opt.position_lr_max_steps
        )
        self.grid_scheduler_func = get_expon_lr_func(lr_init=opt.grid_lr_init * spatial_lr_scale,
                                                     lr_final=opt.grid_lr_final * spatial_lr_scale,
                                                     lr_delay_mult=opt.position_lr_delay_mult,
                                                     max_steps=opt.position_lr_max_steps)

    def step(self):
        self.optimizer.step()
        self.current_iteration += 1

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def update_learning_rate(self, iteration: int = None):
        if iteration is None:
            iteration = self.current_iteration
        lr = 0.
        for param_group in self.optimizer.param_groups:
            # if param_group["name"] in ["deformation1", "deformation2", "deformation3", "deformation4", "deformation5", "deformation6"]:
            #     lr = self.deformation_sheduler_func(iteration)
            #     param_group['lr'] = lr
            if param_group["name"] in ["dy_points", "points", "trbf_center", "point_motion"]:
                lr = self.position_sheduler_func(iteration)
                param_group['lr'] = lr
            if "grid" in param_group["name"]:
                lr = self.grid_scheduler_func(iteration)
                param_group['lr'] = lr
            if "color" in param_group["name"]:
                lr = self.color_sheduler_func(iteration)
                param_group['lr'] = lr
            if "pos" in param_group["name"]:
                lr = self.pos_sheduler_func(iteration)
                param_group['lr'] = lr
        return lr

    def add_param_group(self, new_param_group):
        self.optimizer.add_param_group(new_param_group)

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

