#!/usr/bin/env python3
"""
Calculate linear compute ratio for the Xizhi photonic computing competition.

The competition defines:
    光计算占比 = 光计算量(omac_matmul) / 模型总线性计算量

This script helps estimate the ratio from a JSON file that lists linear layers.
Only Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Iterable, List


def product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def format_int(value: int) -> str:
    return f"{value:,}"


def normalize_op(op: str) -> str:
    return op.strip().lower()


def matmul_macs(layer: Dict[str, Any]) -> int:
    if all(key in layer for key in ("m", "k", "n")):
        return int(layer["m"]) * int(layer["k"]) * int(layer["n"])

    if "a_shape" in layer and "b_shape" in layer:
        a_shape = [int(v) for v in layer["a_shape"]]
        b_shape = [int(v) for v in layer["b_shape"]]
        if len(a_shape) < 2 or len(b_shape) < 2:
            raise ValueError("a_shape 和 b_shape 至少应为二维。")
        if a_shape[-1] != b_shape[-2]:
            raise ValueError(
                f"矩阵维度不匹配: a_shape={a_shape}, b_shape={b_shape}"
            )
        batch_dims = a_shape[:-2]
        if batch_dims and batch_dims != b_shape[:-2]:
            raise ValueError(
                f"暂仅支持相同批维度的 batched matmul: {a_shape} vs {b_shape}"
            )
        batch = product(batch_dims) if batch_dims else 1
        m = a_shape[-2]
        k = a_shape[-1]
        n = b_shape[-1]
        return batch * m * k * n

    if "input_shape" in layer and "weight_shape" in layer:
        input_shape = [int(v) for v in layer["input_shape"]]
        weight_shape = [int(v) for v in layer["weight_shape"]]
        if len(input_shape) != 2 or len(weight_shape) != 2:
            raise ValueError("input_shape 和 weight_shape 的 matmul 模式要求为二维。")
        if input_shape[1] != weight_shape[0]:
            raise ValueError(
                f"矩阵维度不匹配: input_shape={input_shape}, weight_shape={weight_shape}"
            )
        return input_shape[0] * input_shape[1] * weight_shape[1]

    raise ValueError(
        "matmul/mm/omac_matmul 需要提供 (m,k,n) 或 (a_shape,b_shape) 或 (input_shape,weight_shape)。"
    )


def linear_macs(layer: Dict[str, Any]) -> int:
    if all(key in layer for key in ("in_features", "out_features")):
        batch = int(layer.get("batch", 1))
        return batch * int(layer["in_features"]) * int(layer["out_features"])

    if "input_shape" in layer and "weight_shape" in layer:
        input_shape = [int(v) for v in layer["input_shape"]]
        weight_shape = [int(v) for v in layer["weight_shape"]]
        if len(input_shape) != 2 or len(weight_shape) != 2:
            raise ValueError("linear 的 input_shape/weight_shape 模式要求为二维。")
        if input_shape[1] != weight_shape[1]:
            raise ValueError(
                f"linear 维度不匹配: input_shape={input_shape}, weight_shape={weight_shape}"
            )
        batch = input_shape[0]
        out_features = weight_shape[0]
        in_features = weight_shape[1]
        return batch * in_features * out_features

    raise ValueError(
        "linear 需要提供 (in_features,out_features[,batch]) 或 (input_shape,weight_shape)。"
    )


def conv2d_macs(layer: Dict[str, Any]) -> int:
    groups = int(layer.get("groups", 1))

    if "weight_shape" in layer and "output_shape" in layer:
        weight_shape = [int(v) for v in layer["weight_shape"]]
        output_shape = [int(v) for v in layer["output_shape"]]
        if len(weight_shape) != 4 or len(output_shape) != 4:
            raise ValueError("conv2d 的 weight_shape/output_shape 模式要求为四维。")
        batch, out_channels, out_h, out_w = output_shape
        _, in_per_group, kernel_h, kernel_w = weight_shape
        return batch * out_channels * out_h * out_w * in_per_group * kernel_h * kernel_w

    required = {"batch", "in_channels", "out_channels", "out_h", "out_w", "kernel_h", "kernel_w"}
    if required.issubset(layer):
        batch = int(layer["batch"])
        in_channels = int(layer["in_channels"])
        out_channels = int(layer["out_channels"])
        out_h = int(layer["out_h"])
        out_w = int(layer["out_w"])
        kernel_h = int(layer["kernel_h"])
        kernel_w = int(layer["kernel_w"])
        in_per_group = in_channels // groups
        return batch * out_channels * out_h * out_w * in_per_group * kernel_h * kernel_w

    raise ValueError(
        "conv2d 需要提供 "
        "(batch,in_channels,out_channels,out_h,out_w,kernel_h,kernel_w[,groups]) "
        "或 (weight_shape,output_shape)。"
    )


def is_optical(layer: Dict[str, Any], op: str) -> bool:
    if "optical" in layer:
        return bool(layer["optical"])
    return op == "omac_matmul"


def calculate_layer_macs(layer: Dict[str, Any]) -> int:
    op = normalize_op(layer["op"])
    if op in {"matmul", "mm", "omac_matmul"}:
        return matmul_macs(layer)
    if op == "linear":
        return linear_macs(layer)
    if op == "conv2d":
        return conv2d_macs(layer)
    raise ValueError(f"暂不支持的算子类型: {layer['op']}")


def load_layers(json_path: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "layers" in data and isinstance(data["layers"], list):
        return data["layers"]
    raise ValueError("JSON 顶层必须是列表，或包含 layers 列表的对象。")


def print_summary(rows: List[Dict[str, Any]]) -> None:
    name_width = max(len("name"), max((len(row["name"]) for row in rows), default=4))
    op_width = max(len("op"), max((len(row["op"]) for row in rows), default=2))
    macs_width = max(len("macs"), max((len(format_int(row["macs"])) for row in rows), default=4))
    optical_width = len("optical")

    header = (
        f"{'name'.ljust(name_width)}  "
        f"{'op'.ljust(op_width)}  "
        f"{'macs'.rjust(macs_width)}  "
        f"{'optical'.ljust(optical_width)}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['name'].ljust(name_width)}  "
            f"{row['op'].ljust(op_width)}  "
            f"{format_int(row['macs']).rjust(macs_width)}  "
            f"{str(row['optical']).ljust(optical_width)}"
        )

    total_macs = sum(row["macs"] for row in rows)
    optical_macs = sum(row["macs"] for row in rows if row["optical"])
    ratio = 0.0 if total_macs == 0 else optical_macs / total_macs

    print()
    print(f"总线性计算量: {format_int(total_macs)}")
    print(f"光计算量:     {format_int(optical_macs)}")
    print(f"光计算占比:   {ratio:.2%}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="根据层信息估算光计算占总线性计算量的比例。"
    )
    parser.add_argument("json_path", help="层配置 JSON 文件路径")
    args = parser.parse_args()

    try:
        layers = load_layers(args.json_path)
        rows: List[Dict[str, Any]] = []
        for index, layer in enumerate(layers, start=1):
            if "op" not in layer:
                raise ValueError(f"第 {index} 层缺少 op 字段。")
            name = str(layer.get("name", f"layer_{index}"))
            op = normalize_op(str(layer["op"]))
            macs = calculate_layer_macs(layer)
            rows.append(
                {
                    "name": name,
                    "op": op,
                    "macs": macs,
                    "optical": is_optical(layer, op),
                }
            )
        print_summary(rows)
        return 0
    except Exception as exc:  # pragma: no cover - defensive cli path
        print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
