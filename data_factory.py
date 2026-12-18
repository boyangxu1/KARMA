from typing import Dict, Any
import inspect

from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────────────────────
#  Time-LLM 自带预测数据集
# ──────────────────────────────────────────────────────────────────────────────
from data_provider.data_loader import (
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Custom,
    Dataset_M4,
)

# ──────────────────────────────────────────────────────────────────────────────
#  新增：Raman 多实例分类数据集和單光譜分類数据集
# ──────────────────────────────────────────────────────────────────────────────
from data_provider.raman_single import RamanSingle

# CLI --data 名称 ↔ 数据集类
DATA_DICT: Dict[str, Any] = {
    "raman_single": RamanSingle,

}


# ──────────────────────────────────────────────────────────────────────────────
#  辅助函数
# ──────────────────────────────────────────────────────────────────────────────
def _filter_kwargs(func, kwargs):
    """根据目标函数签名过滤掉无用参数（如 seq_len 等预测特有字段）"""
    valid = inspect.signature(func).parameters
    return {k: v for k, v in kwargs.items() if k in valid}


# ──────────────────────────────────────────────────────────────────────────────
#  工厂主入口
# ──────────────────────────────────────────────────────────────────────────────
def data_provider(args, flag: str, **extra):
    """
    Parameters
    ----------
    args : argparse.Namespace
        由 run_main.py / run_cls.py 解析得到的参数集合
    flag : {"train", "val", "test"}
        数据划分标记
    """
    if args.data not in DATA_DICT:
        raise ValueError(f"Unknown --data '{args.data}'. "
                         f"Available: {list(DATA_DICT)}")

    DatasetClass = DATA_DICT[args.data]

    # ───────── 通用 Loader 超参数 ─────────
    shuffle    = flag == "train"
    drop_last  = True
    batch_size = args.batch_size

    # ───────── 预测任务默认参数 ─────────
    dataset_kwargs = dict(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=0 if args.embed != "timeF" else 1,
        freq=args.freq,
        percent=getattr(args, "percent", 100),
        seasonal_patterns=args.seasonal_patterns,
    )

    if args.data == "raman_single":
        dataset_kwargs = {
            "csv_path": f"{args.root_path}/{args.data_path}",
            "split": flag,
        }

    # 实例化数据集
    dataset = DatasetClass(**dataset_kwargs)

    # 若数据集实现自定义 collate_fn，则使用之
    collate_fn = getattr(dataset, "collate_fn", None)

    drop_last = True if flag == "train" else False
    print(f"[DEBUG][data_factory] {flag}_loader drop_last: {drop_last}, batch_size: {batch_size}")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )


    return dataset, dataloader
