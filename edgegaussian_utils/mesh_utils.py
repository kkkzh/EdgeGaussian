import pymeshlab as pml


def decimate_and_refine_mesh(verts, faces, mask, decimate_ratio=0.1, refine_size=0.01, refine_remesh_size=0.01, console=None):
    # verts: [N, 3]
    # faces: [M, 3]
    # mask: [M], 0 denotes do nothing, 0.5 denotes decimation, 1 denotes subdivision

    m = pml.Mesh(verts, faces, f_scalar_array=mask)
    ms = pml.MeshSet()
    ms.add_mesh(m, 'mesh')  # will copy!

    # decimate and remesh
    ms.compute_selection_by_condition_per_face(condselect='(fq < 0.6)')
    if decimate_ratio > 0:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int((1 - decimate_ratio) * (mask < 0.6).sum()), selected=True)
    if refine_remesh_size > 0:
        ms.meshing_isotropic_explicit_remeshing(iterations=1, targetlen=pml.AbsoluteValue(refine_remesh_size), selectedonly=True, splitflag=False)
        console.print(f"After remesh verts: {ms.current_mesh().vertex_number()},  faces: {ms.current_mesh().face_number()}")
    # repair
    ms.set_selection_none(allfaces=True)
    ms.meshing_repair_non_manifold_edges(method=0)
    ms.meshing_repair_non_manifold_vertices(vertdispratio=0)

    # refine
    if refine_size > 0:
        ms.compute_selection_by_condition_per_face(condselect='(fq == 1)')
        ms.meshing_surface_subdivision_midpoint(iterations=1, threshold=pml.AbsoluteValue(refine_size), selected=True)

    # extract mesh
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    return verts, faces
