__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"

import shutil
import tempfile

import yaml
from accelerate import Accelerator, DistributedDataParallelKwargs
from scipy.ndimage import generate_binary_structure
from skimage.filters import threshold_yen
from sklearn.metrics import average_precision_score

from andi.diffusion.process import *
from andi.models.unet import *
from andi.utils import *
from andi.runtime.artifacts import write_json


@torch.no_grad()
def score_maps(anomaly_map, my_labels, conf, patients=None):
    threshold_test = [
        round(x, 3)
        for x in np.arange(conf["thr_start"], conf["thr_end"], conf["thr_step"])
    ]

    dice_scores = {i: [] for i in threshold_test}

    dice_scores_mf = {i: [] for i in threshold_test}

    my_auprs = {i: [] for i in ["aupr no median", "aupr"]}

    anomaly_map_mf = torch.clone(anomaly_map)
    anomaly_map_mf = median_filter_3D(
        anomaly_map_mf, kernelsize=conf["kernel_size"]
    )
    my_labels = my_labels.contiguous()
    anomaly_map = norm_tensor(anomaly_map)
    anomaly_map_mf = norm_tensor(anomaly_map_mf)

    anomaly_map = anomaly_map.contiguous()
    anomaly_map_mf = anomaly_map_mf.contiguous()
    aupr = average_precision_score(my_labels.view(-1), anomaly_map.view(-1))
    my_auprs["aupr no median"].extend([aupr])
    aupr = average_precision_score(
        my_labels.view(-1), anomaly_map_mf.view(-1)
    )
    my_auprs["aupr"].extend([aupr])
    for key in dice_scores:
        segmentation = torch.where(anomaly_map > key, 1.0, 0.0)
        segmentation = segmentation.type(torch.bool)
        segmentation_mf = torch.where(anomaly_map_mf > key, 1.0, 0.0)
        segmentation_mf = segmentation_mf.type(torch.bool)
        dice_scores[key].extend(
            [float(x) for x in dice(segmentation, my_labels)]
        )
        if patients is not None:
            patients(key, 0, dice_scores[key], segmentation, my_labels)
        dice_scores[key] = np.mean(np.asarray(dice_scores[key]))
        dice_scores_mf[key].extend(
            [float(x) for x in dice(segmentation_mf, my_labels)]
        )
        if patients is not None:
            patients(key, conf['kernel_size'], dice_scores_mf[key], segmentation_mf, my_labels)
        dice_scores_mf[key] = np.mean(np.asarray(dice_scores_mf[key]))

    yen_segmentation = torch.zeros_like(anomaly_map)
    struc = generate_binary_structure(conf["rank"], conf["connectivity"])

    for j, volume in enumerate(anomaly_map):
        thr = threshold_yen(volume.numpy())
        segmentation = torch.where(volume > thr, 1.0, 0.0)
        yen_segmentation[j] = segmentation
    yen_segmentation = bin_dilation(yen_segmentation, struc)
    dice_scores["yen"] = []
    dice_scores["yen"].extend(
        [float(x) for x in dice(yen_segmentation, my_labels)]
    )
    if patients is not None:
        patients('yen', 0, dice_scores['yen'], yen_segmentation, my_labels)
    dice_scores["yen"] = np.mean(np.asarray(dice_scores["yen"]))

    for j, volume in enumerate(anomaly_map_mf):
        thr = threshold_yen(volume.numpy())
        segmentation = torch.where(volume > thr, 1.0, 0.0)
        yen_segmentation[j] = segmentation
    yen_segmentation = bin_dilation(yen_segmentation, struc)
    dice_scores_mf["yen"] = []
    dice_scores_mf["yen"].extend(
        [float(x) for x in dice(yen_segmentation, my_labels)]
    )
    if patients is not None:
        patients('yen', conf['kernel_size'], dice_scores_mf['yen'], yen_segmentation, my_labels)
    dice_scores_mf["yen"] = np.mean(np.asarray(dice_scores_mf["yen"]))

    dice_scores["AUPRC"] = my_auprs["aupr no median"][0]
    dice_scores_mf["AUPRC"] = my_auprs["aupr"][0]
    df = pd.DataFrame.from_dict(
        dice_scores, orient="index", columns=["value"]
    )
    df.index.name = "thr"
    df_mf = pd.DataFrame.from_dict(
        dice_scores_mf, orient="index", columns=["value"]
    )
    df_mf.index.name = "thr"
    df.to_csv(conf["output"])
    df_mf.to_csv(conf["output_mf"])


def read_score_csv(conf, path):
    if not path.read_bytes().endswith(b'\n'):
        raise ValueError(f'Incomplete score CSV: {path}')
    table = pd.read_csv(path, dtype={'thr': str})
    expected = [str(round(x, 3)) for x in np.arange(conf['thr_start'], conf['thr_end'], conf['thr_step'])]
    if list(table.columns) != ['thr', 'value'] or table['thr'].tolist() != expected + ['yen', 'AUPRC']:
        raise ValueError(f'Incomplete score CSV: {path}')
    values = table['value'].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f'Invalid score CSV: {path}')
    return dict(auprc=float(values[-1]), dice=float(values[-2]), ceiling_dice=float(values[:-2].max()))


def cached_scores(conf, output, kernels):
    paths = {0: output / 'ANDi.csv', **{k: output / f'ANDi_mf{k}.csv' for k in kernels}}
    try:
        return {str(k): read_score_csv(conf, path) for k, path in paths.items()}
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def preserve_score_csvs(output, kernels):
    paths = [output / 'ANDi.csv', *[output / f'ANDi_mf{k}.csv' for k in kernels]]
    existing = [path for path in paths if path.exists()]
    if existing:
        archive = tempfile.mkdtemp(prefix='incomplete-', dir=output)
        for path in existing:
            shutil.copy2(path, archive)


def score_saved_maps(conf, root, ids, configs, destination, shape, kernels=(3, 5), resume=False):
    results = {}
    labels = None
    for name in configs:
        output = destination / name
        output.mkdir(parents=True, exist_ok=True)
        cached = cached_scores(conf, output, kernels) if resume else None
        if cached is not None:
            results[name] = cached
            print(f'Reusing complete score CSVs: {name}', flush=True)
            continue
        if resume:
            preserve_score_csvs(output, kernels)
        if labels is None:
            labels = np.empty((len(ids), *shape), dtype=bool)
            for i, subject in enumerate(ids):
                with np.load(root / f'{subject}.npz', allow_pickle=False) as saved:
                    labels[i] = np.unpackbits(saved['label']).reshape(shape)
        maps = np.empty((len(ids), *shape), np.float32)
        for i, subject in enumerate(ids):
            with np.load(root / f'{subject}.npz', allow_pickle=False) as saved:
                maps[i] = saved[name]
        results[name] = {}
        for kernel in kernels:
            scoring = conf | dict(kernel_size=kernel, output=str(output / 'ANDi.csv'),
                                  output_mf=str(output / f'ANDi_mf{kernel}.csv'))
            score_maps(torch.from_numpy(maps), torch.from_numpy(labels), scoring)
            for key, path in [(0, output / 'ANDi.csv'), (kernel, output / f'ANDi_mf{kernel}.csv')]:
                results[name][str(key)] = read_score_csv(conf, path)
        del maps
    write_json(destination / 'results.json', results)
    return results


def load_model(conf, device):
    model = UNet().to(device=device)
    model.load_state_dict(torch.load(conf["model"]), strict=True)
    diffusion = Diffusion(
        noise_steps=conf["noise_steps"], img_size=conf["size"],
        beta_start=conf["beta_start"], beta_end=conf["beta_end"], device=device,
    )
    return model, diffusion


def image_batches(image, conf):
    image = (image * 2) - 1
    image = torch.permute(image, (0, 4, 1, 2, 3))
    image = image.view(-1, image.shape[2], image.shape[3], image.shape[4])
    return torch.split(image, conf["size_splits"])


def main():
    with open("./conf/eval.yml", "r") as file_object:
        conf = yaml.load(file_object, Loader=yaml.SafeLoader)
        torch.manual_seed(conf["seed"])

        kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        accelerator = Accelerator(kwargs_handlers=[kwargs])
        device = accelerator.device
        model, diffusion = load_model(conf, device)
        dataloader = MRI_Volume(
            conf,
            hist=False,
            shift=(True if "shifts" in conf["dataset_path"] else False),
        )

        model, dataloader = accelerator.prepare(model, dataloader)
        pbar = tqdm(dataloader)

        with torch.no_grad():
            my_volume = []
            my_labels = []
            for i, (image, label) in enumerate(pbar):
                num_volumes = image.shape[0]
                num_slices = image.shape[4]
                split = image_batches(image, conf)
                dts_list = []
                for my_tensor in split:
                    dts = diffusion.normative_diffusion(
                        model,
                        my_tensor,
                        conf["start"],
                        conf["stop"],
                        conf["pyramid"],
                        conf["discount"],
                    ).to("cpu")
                    dts_list.append(dts)

                dts_list = torch.cat(dts_list, dim=0)
                if conf["gmean"] == True:
                    aggregation = gmean(dts_list, dim=1)
                else:
                    aggregation = torch.mean(dts_list, dim=1)

                aggregation = aggregation.view(
                    num_volumes,
                    num_slices,
                    aggregation.shape[1],
                    aggregation.shape[2],
                    aggregation.shape[3],
                )
                aggregation = torch.permute(aggregation, (0, 2, 3, 4, 1))
                aggregation = aggregation.to(device)
                aggregation, label = accelerator.gather_for_metrics(
                    (aggregation, label)
                )
                my_labels.append(label.type(torch.bool).to("cpu"))
                my_volume.append(aggregation.to("cpu"))

            if accelerator.is_main_process:
                my_volume = torch.cat(my_volume, dim=0)
                my_labels = torch.cat(my_labels, dim=0)
                if conf["max"] == True:
                    anomaly_map = torch.max(my_volume, dim=1)[0]
                else:
                    anomaly_map = torch.mean(my_volume, dim=1)

                if "anomaly_map_output" in conf:
                    np.save(conf["anomaly_map_output"], anomaly_map.numpy(), allow_pickle=False)
                    np.save(conf["label_output"], my_labels.numpy(), allow_pickle=False)

                score_maps(anomaly_map, my_labels, conf)


if __name__ == "__main__":
    main()
