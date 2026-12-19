
import os, sys, time, json
import numpy as np
from etils import epath
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module, first_order_fitter, forward, parameters as parameters_module, sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor, gmr as gmr_processor, intrinsics, landmark_weights, landmarks as landmarks_processor, pipeline as pipeline_module, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy
import mediapy as media

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
t0 = time.time()
sample = sample_data_loader.load_sample(src)
print('scenario', sample.scenario, sample.images.shape, [p.name for p in sample.media_paths], flush=True)
V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
lm = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE)
gm = gmr.GMRModel.from_remote(version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE, signature='inference_with_camera_to_image')
gnp = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=HEAD)
gj = gnm_jax.GNM.from_gnm(gnp)
print('models loaded', round(time.time()-t0), 's', flush=True)
det = iterative_detector.IterativeDetector(model=lm)
sc = sample.scenario
builder = collection_builder.CollectionBuilder.from_scenario(sc, gnm_np=gnp, image_processor=sample.image_processor)
fitter = first_order_fitter.FirstOrderFitter(
    stages=presets.presets_for_scenario(sc),
    forward_fn=lambda p, c: forward.landmark_fitting_forward(gnm_jnp=gj, parameters=p, collection=c),
    losses=face_losses.build_face_loss(gnm_np=gnp), verbose=False)
pipe = pipeline_module.ProcessorPipeline(processors=(
    builder.processors[0],
    box_processor.IndependentImageBoxProcessor(detector=det),
    landmarks_processor.DenseLandmarksProcessor(model=lm),
    *builder.processors[1:],
    landmark_weights.OutOfFrameWeightsProcessor(),
    intrinsics.IntrinsicsFromImageSizeProcessor(),
    gmr_processor.GMRProcessor(model=gm, gnm_np=gnp),
    pnp_initializer.GNMPnPInitializer(gnm_np=gnp),
    fitter))
obs, fp = pipe.process(collection_module.Collection(), parameters_module.FittingParameters())
print('fit done', round(time.time()-t0), 's', flush=True)
fo = forward.landmark_fitting_forward(gnm_jnp=gj, parameters=fp, collection=obs)
verts = np.asarray(fo.vertices)
v2d = np.asarray(fo.camera.project(fo.vertices))
cam = fo.camera
g = fp.gnm
ident = np.asarray(g.identity.value); expr = np.asarray(g.expression.value)
neutral = gnp(identity=ident.reshape(-1, ident.shape[-1])[0])
np.savez(out + '/fit.npz',
    verts=verts, v2d=v2d, neutral=np.asarray(neutral),
    identity=ident, expression=expr, rotations=np.asarray(g.rotations.value), translation=np.asarray(g.translation.value),
    w2c=np.asarray(cam.world_to_camera_matrix), K=np.asarray(cam.intrinsic_matrix),
    lm_target=np.asarray(obs.points), lm_fit=np.asarray(fo.landmarks_2d),
    tri=np.asarray(gnp.triangles), tri_uv=np.asarray(gnp.triangle_uvs_udim), tri_tile=np.asarray(gnp.triangle_udim_tiles),
    images=np.asarray(sample.images), names=np.array([p.name for p in sample.media_paths]))
err = np.linalg.norm(np.asarray(fo.landmarks_2d) - np.asarray(obs.points)[..., :2], axis=-1)
print('landmark px err per image (median):', np.round(np.median(err.reshape(err.shape[1], -1), axis=-1), 2).tolist(), flush=True)
viz = gnm_mesh.GNMMeshVisualizer(gnm_np=gnp)
try:
    r = viz.visualize(obs, fp)
finally:
    viz.close()
r = np.asarray(r)
print('render', r.shape, flush=True)
for i in range(r.shape[1]):
    media.write_image(f'{out}/overlay_{i}.png', r[0, i, 0])
print('all done', round(time.time()-t0), 's', flush=True)
