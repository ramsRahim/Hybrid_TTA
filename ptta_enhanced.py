import logging
import torch
import argparse

from core.configs import cfg
from core.utils import *
from core.model import build_model
from core.data import build_loader
from core.optim import build_optimizer
from core.adapter import build_adapter
from core.utils.result_precess_enhanced import ClassWiseResultProcessor
from tqdm import tqdm
from setproctitle import setproctitle


def get_class_names(dataset):
    """Get class names for the dataset"""
    if dataset == "cifar10":
        return [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
    elif dataset == "cifar100":
        return [
            'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
            'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
            'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
            'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
            'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
            'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
            'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
            'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
            'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
            'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
            'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
            'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
            'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
            'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
            'worm'
        ]
    else:
        return [f"Class_{i}" for i in range(100)]  # Generic fallback


def testTimeAdaptation(cfg):
    logger = logging.getLogger("TTA.test_time")
    # model, optimizer
    model = build_model(cfg)

    optimizer = build_optimizer(cfg)

    tta_adapter = build_adapter(cfg)

    tta_model = tta_adapter(cfg, model, optimizer)
    tta_model.cuda()

    loader, _ = build_loader(cfg, cfg.CORRUPTION.DATASET, cfg.CORRUPTION.TYPE, cfg.CORRUPTION.SEVERITY)
    
    # Get dataset info for enhanced processor
    dataset = cfg.CORRUPTION.DATASET
    class_names = get_class_names(dataset)
    
    # Create domain_id_to_name mapping (from original loader processor)
    domain_id_to_name = {}
    severity = cfg.CORRUPTION.SEVERITY
    corruptions = cfg.CORRUPTION.TYPE
    for i_s, sev in enumerate(severity):
        for i_c, corruption in enumerate(corruptions):
            d_name = f"{corruption}_{sev}"
            d_id = i_s * len(corruptions) + i_c
            domain_id_to_name[d_id] = d_name
    
    # Use enhanced processor
    processor = ClassWiseResultProcessor(domain_id_to_name, class_names)

    tbar = tqdm(loader)
    for batch_id, data_package in enumerate(tbar):
        data, label, domain = data_package["image"], data_package['label'], data_package['domain']
        if len(label) == 1:
            continue  # ignore the final single point
        data, label = data.cuda(), label.cuda()
        output = tta_model(data)
        predict = torch.argmax(output, dim=1)
        accurate = (predict == label)
        
        # Enhanced processing with class information
        processor.process(accurate, label, domain)
        
        if batch_id % 10 == 0:
            if hasattr(tta_model, "mem"):
                tbar.set_postfix(acc=processor.cumulative_acc(), bank=tta_model.mem.get_occupancy())
            elif hasattr(tta_model, "mem_positive"):
                tbar.set_postfix(acc=processor.cumulative_acc(), 
                               pos_bank=tta_model.mem_positive.get_occupancy(),
                               neg_bank=tta_model.mem_negative.get_occupancy())
            else:
                tbar.set_postfix(acc=processor.cumulative_acc())

    processor.calculate()

    # Log results with different levels of detail
    logger.info(f"All Results (Domain-wise + Class-wise):\n{processor.info(show_class_wise=True, show_detailed=False)}")
    
    # Optionally save detailed results
    if cfg.DEBUG > 0:
        logger.info(f"Detailed Results:\n{processor.info(show_class_wise=True, show_detailed=True)}")
        
        # Save class-wise summary to file
        class_summary = processor.get_class_wise_summary()
        import json
        summary_file = f"{cfg.OUTPUT_DIR}/class_wise_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(class_summary, f, indent=2)
        logger.info(f"Class-wise summary saved to {summary_file}")


def main():
    parser = argparse.ArgumentParser("Enhanced TTA with Class-wise Analysis!")
    parser.add_argument(
        '-acfg',
        '--adapter-config-file',
        metavar="FILE",
        default="",
        help="path to adapter config file",
        type=str)
    parser.add_argument(
        '-dcfg',
        '--dataset-config-file',
        metavar="FILE",
        default="",
        help="path to dataset config file",
        type=str)
    parser.add_argument(
        '-ocfg',
        '--order-config-file',
        metavar="FILE",
        default="",
        help="path to order config file",
        type=str)
    parser.add_argument(
        'opts',
        help='modify the configuration by command line',
        nargs=argparse.REMAINDER,
        default=None)

    args = parser.parse_args()

    if len(args.opts) > 0:
        args.opts[-1] = args.opts[-1].strip('\r\n')

    torch.backends.cudnn.benchmark = True

    cfg.merge_from_file(args.adapter_config_file)
    cfg.merge_from_file(args.dataset_config_file)
    if not args.order_config_file == "":
        cfg.merge_from_file(args.order_config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    ds = cfg.CORRUPTION.DATASET
    adapter = cfg.ADAPTER.NAME
    setproctitle(f"TTA:{ds:>8s}:{adapter:<10s}")

    if cfg.OUTPUT_DIR:
        mkdir(cfg.OUTPUT_DIR)

    logger = setup_logger('TTA', cfg.OUTPUT_DIR, 0, filename=cfg.LOG_DEST)
    logger.info(args)

    logger.info(f"Loaded configuration file: \n"
                f"\tadapter: {args.adapter_config_file}\n"
                f"\tdataset: {args.dataset_config_file}\n"
                f"\torder: {args.order_config_file}")
    logger.info("Running with config:\n{}".format(cfg))

    set_random_seed(cfg.SEED)
    testTimeAdaptation(cfg)


if __name__ == "__main__":
    main()