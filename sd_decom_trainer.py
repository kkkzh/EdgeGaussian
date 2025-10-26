import os
import sys

from thirdparty.gaussian_splatting.helper3dg import getparser
from edgegaussian_trainers.tdgs import sd_decouple_tdgs_trainer, sd_decouple_sugar_trainer, sd_decouple_sugar_trainer_wo_reg
from edgegaussian_trainers.sd_mesh_gs_hybrid import sd_decouple_refined_times


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


if __name__ == "__main__":
    args, mp_extract, op_extract, pp_extract = getparser()

    coarse_args = AttrDict({
        'logger': args.logger,  # None for debug, 'wandb' or 'tb'
        'exp_name': None,
        'iteration_to_load': 7000,
        'estimation_factor': 0.1,
        'normal_factor': 0.2,
        'opt': args,
        'DyModelParams': mp_extract,
        'DyOptimizationParams': op_extract,
        'DyPipelineParams': pp_extract
    })

    if args.regularization_type == 'sdf':
        sd_decouple_sugar_trainer(coarse_args)
    elif args.regularization_type == 'wo':
        sd_decouple_sugar_trainer_wo_reg(coarse_args)
    elif args.regularization_type == 'sdf602':
        from edgegaussian_trainers.tdgs import sd_decouple_sugar_trainer_60_ms
        sd_decouple_sugar_trainer_60_ms(coarse_args)
    elif args.regularization_type == 'sdf601':
        from edgegaussian_trainers.tdgs import sd_decouple_sugar_trainer_60_blur_split

        sd_decouple_sugar_trainer_60_blur_split(coarse_args)
    elif args.regularization_type == 'sdf60':
        from edgegaussian_trainers.tdgs import sd_decouple_sugar_trainer_60
        sd_decouple_sugar_trainer_60(coarse_args)

    elif args.regularization_type == 'refine':
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
        sd_decouple_refined_times(coarse_args, coarse_sugar_path)
    elif args.regularization_type == 'refine-wo-specular':
        from edgegaussian_trainers.sd_mesh_gs_hybrid import sd_decouple_refined_times_wo_specular
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
        sd_decouple_refined_times_wo_specular(coarse_args, coarse_sugar_path)
    elif args.regularization_type == 'refine-wo-distillation':
        from edgegaussian_trainers.sd_mesh_gs_hybrid import sd_decouple_refined_times_wo_distillation
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
        sd_decouple_refined_times_wo_distillation(coarse_args, coarse_sugar_path)
    elif args.regularization_type == 'refine-100K':
        from edgegaussian_trainers.sd_mesh_gs_hybrid import sd_decouple_refined_times_100K
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
        sd_decouple_refined_times_100K(coarse_args, coarse_sugar_path)
    elif args.regularization_type == 'base':
        from edgegaussian_trainers.sd_mesh_gs_hybrid import sd_decouple_refined_times_base
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
        sd_decouple_refined_times_base(coarse_args, coarse_sugar_path)
    else:
        sd_decouple_tdgs_trainer(coarse_args)

