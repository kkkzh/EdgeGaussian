import os
import math

from thirdparty.gaussian_splatting.helper3dg import getparser
from edgegaussian_extractors.sd_static_mesh import extract_mesh_from_sd_sugar, sd_static_texture_extractor


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


if __name__ == "__main__":
    args, mp_extract, op_extract, pp_extract = getparser()

    if args.regularization_type == 'sdf':
        coarse_sugar_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)

        coarse_mesh_args = AttrDict({
            'iteration_to_load': 7000,
            'coarse_model_path': coarse_sugar_path,
            'decimation_target': args.n_vertices_in_mesh,
            'mesh_output_dir': None,
            'use_centers_to_extract_mesh': False,
            'use_marching_cubes': False,
            'use_vanilla_3dgs': False,
            'opt': args,
            'DyModelParams': mp_extract,
            'DyOptimizationParams': op_extract,
            'DyPipelineParams': pp_extract
        })

        extract_mesh_from_sd_sugar(coarse_mesh_args)
    elif args.regularization_type == 'refine':
        coarse_mesh_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)

        frame_idx = [math.ceil(args.time_duration[0] * 30), math.ceil(args.time_duration[1] * 30)]
        refined_sugar_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], f"frame_{frame_idx[0]}_to_{frame_idx[1]}", args.refined_name)
        if not os.path.exists(os.path.join(refined_sugar_path, 'best.pt')):
            refined_sugar_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)
        refined_mesh_args = AttrDict({
            'coarse_mesh_path': coarse_mesh_path,
            'refined_model_path': refined_sugar_path,
            'mesh_output_dir': None,
            'opt': args,
            'DyModelParams': mp_extract,
            'DyOptimizationParams': op_extract,
            'DyPipelineParams': pp_extract
        })
        sd_static_texture_extractor(refined_mesh_args)
