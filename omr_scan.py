#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机读答题卡批量识别工具（适配天津世纪斯腾 Y21178 标准 105 题卡）

功能：
  输入手机拍摄的答题卡照片（支持 JPG / PNG / HEIC 等），几秒钟批量输出：
  - 识别结果.xlsx / 识别结果.csv：每张卡一行（学号/准考证号 + 1~N 题原始填涂字母）
  - 待复核局部拼图.jpg：自动裁出全部空涂、擦痕、偏浅填涂或单选多涂项，方便 10 秒人工终核

核心原理：
  1. 放弃易受纸边/叠卡干扰的纸角检测，改用卡面静态印刷区的 SIFT 特征 + MAGSAC 单应矩阵，
     将每张照片精确对齐到标准版面（1000 x 1414）。
  2. 对齐后，准考证号（9x10）与 1-105 题（105x4）全部落在已标定的固定像素框内，杜绝整行错位。
  3. 准考证号区采用红通道（自动消除红色印刷格与数字），答题区采用灰度通道；
     均用大核形态学闭运算估计局部白纸背景，再做单卡自适应归一化判定，不受阴影与轻重涂影响。

用法示例：
  python3 omr_scan.py ./photos -o 识别结果.xlsx
  python3 omr_scan.py ./photos --questions 40 --single 30 -o 识别结果.xlsx
  python3 omr_scan.py ./batch1 ./batch2 --questions 105 -o 全部结果.xlsx
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

CANON_W, CANON_H = 1000, 1414
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

# 归一化填涂强度阈值（空涂约 0.00，实涂约 1.00）
ANS_FILL_THRESH = 0.42       # >= 此值判为已涂
ANS_BORDER_LO = 0.25         # [LO, HI] 区间内纳入局部拼图复核（橡皮擦痕 / 极浅填涂）
ANS_BORDER_HI = 0.55
ID_FILL_THRESH = 0.40
ID_MULTI_THRESH = 0.40
ID_LOW_CONF = 0.56

_WORKER_CTX = {}


def imread_unicode(path):
    """支持中文路径、EXIF 自动旋转与 HEIC。"""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_static_mask(shape, num_questions):
    """屏蔽学生手写/填涂区域与纸张外缘，仅在静态印刷区提取对齐特征。"""
    mask = np.full(shape[:2], 255, dtype=np.uint8)
    mask[140:260, 40:325] = 0    # 姓名手写区
    mask[140:435, 360:735] = 0   # 准考证号手写与填涂区
    # 按实际使用题数动态屏蔽答题填涂带，其余空白题带仍可作为静态对齐特征
    if num_questions >= 1:
        mask[485:615, 20:915] = 0    # 1-20
    if num_questions > 20:
        mask[625:755, 20:915] = 0    # 21-40
    if num_questions > 40:
        mask[765:895, 20:915] = 0    # 41-60
    if num_questions > 60:
        mask[905:1035, 20:695] = 0   # 61-75
    if num_questions > 75:
        mask[1045:1175, 20:695] = 0  # 76-90
    if num_questions > 90:
        mask[1185:1320, 20:695] = 0  # 91-105
    mask[:25, :] = 0
    mask[-25:, :] = 0
    mask[:, :25] = 0
    mask[:, -25:] = 0
    return mask


def _init_worker(ref_path, coords_path, num_questions):
    ref_img = imread_unicode(ref_path)
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    mask = build_static_mask(ref_gray.shape, num_questions)
    sift = cv2.SIFT_create(nfeatures=4500)
    kp_ref, des_ref = sift.detectAndCompute(ref_gray, mask)
    kp_pts = np.float32([k.pt for k in kp_ref])
    with open(coords_path, "r", encoding="utf-8") as f:
        cal = json.load(f)
    _WORKER_CTX["sift"] = sift
    _WORKER_CTX["kp_pts"] = kp_pts
    _WORKER_CTX["des_ref"] = des_ref
    _WORKER_CTX["bf"] = cv2.BFMatcher(cv2.NORM_L2)
    _WORKER_CTX["cal"] = cal
    _WORKER_CTX["k_bg"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))


def align_to_template(img):
    """通过静态印刷区 SIFT 特征匹配 + MAGSAC 单应矩阵对齐到标准版面。"""
    sift = _WORKER_CTX["sift"]
    kp_pts = _WORKER_CTX["kp_pts"]
    des_ref = _WORKER_CTX["des_ref"]
    bf = _WORKER_CTX["bf"]

    hh, ww = img.shape[:2]
    for max_side, ratio in ((1400.0, 0.78), (2000.0, 0.80)):
        scale = min(1.0, max_side / max(hh, ww))
        if scale < 1.0:
            im_s = cv2.resize(img, (int(ww * scale), int(hh * scale)), interpolation=cv2.INTER_AREA)
        else:
            im_s = img
        gray_s = cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray_s, None)
        if des is None or len(kp) < 20:
            continue
        matches = bf.knnMatch(des_ref, des, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
        if len(good) < 15:
            continue
        src_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / scale
        dst_pts = np.float32([kp_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 3.0)
        ninl = int(inl.sum()) if inl is not None else 0
        if H is not None and ninl >= 30:
            warp = cv2.warpPerspective(img, H, (CANON_W, CANON_H))
            return warp, ninl
    return None, 0


def process_one_card(task):
    """单张卡完整识别（在工作进程中执行）。"""
    path, num_questions, single_count, id_digits_count, debug_dir, save_all_debug = task
    fname = os.path.basename(path)
    result = {
        "file": fname,
        "id": "",
        "answers": {q: "" for q in range(1, num_questions + 1)},
        "status": "OK",
        "notes": [],
        "inliers": 0,
        "tiles": [],
    }

    try:
        img = imread_unicode(path)
    except Exception as e:
        result["status"] = "失败"
        result["notes"].append(f"图片读取失败：{e}")
        return result

    warp, ninl = align_to_template(img)
    result["inliers"] = ninl
    if warp is None:
        result["status"] = "失败"
        result["notes"].append(f"版面特征对齐失败（内点数={ninl}，请检查是否拍全或对焦模糊）")
        return result

    cal = _WORKER_CTX["cal"]
    k_bg = _WORKER_CTX["k_bg"]

    # 1. 准考证号：红通道去除红色印刷格与数字，再扣局部白纸背景
    R = warp[:, :, 2]
    bg_R = cv2.GaussianBlur(cv2.morphologyEx(R, cv2.MORPH_CLOSE, k_bg), (15, 15), 0)
    dark_R = np.clip(bg_R.astype(np.float32) - R.astype(np.float32), 0, 255)

    # 2. 答题区：灰度图扣局部白纸背景
    G = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    bg_G = cv2.GaussianBlur(cv2.morphologyEx(G, cv2.MORPH_CLOSE, k_bg), (15, 15), 0)
    dark_G = np.clip(bg_G.astype(np.float32) - G.astype(np.float32), 0, 255)

    # ---------- 识别准考证号 / 学号 ----------
    id_raw = np.zeros((id_digits_count, 10), dtype=np.float32)
    for c in range(id_digits_count):
        for d in range(10):
            cx, cy = cal["id"][f"{c}_{d}"]
            x1, x2 = int(round(cx - 9)), int(round(cx + 10))
            y1, y2 = int(round(cy - 5)), int(round(cy + 6))
            id_raw[c, d] = float(dark_R[y1:y2, x1:x2].mean())

    id_blank = float(np.percentile(id_raw, 40))
    id_fill = float(np.median(id_raw.max(axis=1)))
    id_norm = (id_raw - id_blank) / max(id_fill - id_blank, 25.0)

    id_digits = []
    need_full_debug = False
    for c in range(id_digits_count):
        col_s = id_norm[c]
        order = np.argsort(col_s)[::-1]
        d1, d2 = int(order[0]), int(order[1])
        s1, s2 = float(col_s[d1]), float(col_s[d2])
        if s1 < ID_FILL_THRESH:
            id_digits.append("?")
            result["notes"].append(f"学号第{c+1}位未涂(max={s1:.2f})")
            need_full_debug = True
            _add_id_tile(result, warp, cal, fname, c, "?", s1)
        elif s2 >= ID_MULTI_THRESH:
            id_digits.append("?")
            result["notes"].append(f"学号第{c+1}位多涂({d1}:{s1:.2f},{d2}:{s2:.2f})")
            need_full_debug = True
            _add_id_tile(result, warp, cal, fname, c, f"{d1}/{d2}", s1)
        else:
            id_digits.append(str(d1))
            if s1 < ID_LOW_CONF or (s1 - s2) < 0.25:
                result["notes"].append(f"学号第{c+1}位偏浅({d1}:{s1:.2f})")
                _add_id_tile(result, warp, cal, fname, c, str(d1), s1)

    result["id"] = "".join(id_digits)

    # ---------- 识别 1~N 题（抗顶灯反光：盒内像素中位数去印刷字 + 5题分组局部归一化） ----------
    ans_med = np.zeros((num_questions, 4), dtype=np.float32)
    for q in range(1, num_questions + 1):
        for oi, opt in enumerate("ABCD"):
            cx, cy = cal["ans"][f"{q}_{opt}"]
            x1, x2 = int(round(cx - 10)), int(round(cx + 11))
            y1, y2 = int(round(cy - 5)), int(round(cy + 6))
            ans_med[q - 1, oi] = float(np.median(dark_G[y1:y2, x1:x2]))

    ans_blank = float(np.percentile(ans_med, 35))
    row_max = ans_med.max(axis=1)
    filled_all = row_max[row_max > ans_blank + 22.0]
    global_fill = float(np.median(filled_all)) if len(filled_all) >= 3 else (ans_blank + 80.0)

    ans_norm = np.zeros_like(ans_med)
    for blk in range(0, num_questions, 5):
        blk_end = min(blk + 5, num_questions)
        blk_maxes = ans_med[blk:blk_end].max(axis=1)
        filled_blk = blk_maxes[blk_maxes > ans_blank + 22.0]
        if len(filled_blk) >= 2:
            loc_fill = float(np.median(filled_blk))
            denom = max(min(loc_fill, global_fill) - ans_blank, 45.0)
        else:
            denom = max(global_fill - ans_blank, 45.0)
        ans_norm[blk:blk_end] = (ans_med[blk:blk_end] - ans_blank) / denom

    for q in range(1, num_questions + 1):
        row_s = ans_norm[q - 1]
        picked = "".join(opt for oi, opt in enumerate("ABCD") if row_s[oi] >= ANS_FILL_THRESH)
        border = [f"{opt}:{row_s[oi]:.2f}" for oi, opt in enumerate("ABCD")
                  if ANS_BORDER_LO <= row_s[oi] <= ANS_BORDER_HI]
        result["answers"][q] = picked

        flag_tile = False
        is_single = (single_count > 0 and q <= single_count)
        if is_single:
            if len(picked) == 0:
                result["notes"].append(f"Q{q}单选空涂")
                flag_tile = True
                need_full_debug = True
            elif len(picked) > 1:
                result["notes"].append(f"Q{q}单选多涂({picked})")
                flag_tile = True
                need_full_debug = True
            elif border:
                result["notes"].append(f"Q{q}临界({','.join(border)})")
                flag_tile = True
        else:
            if len(picked) == 0:
                result["notes"].append(f"Q{q}空涂")
                flag_tile = True
            elif border:
                result["notes"].append(f"Q{q}临界({','.join(border)})")
                flag_tile = True

        if flag_tile:
            _add_ans_tile(result, warp, cal, fname, q, picked, row_s, border)

    if "?" in result["id"] or result["notes"]:
        result["status"] = "待核验"

    if save_all_debug or need_full_debug:
        _save_full_debug(warp, cal, result, num_questions, id_digits_count, debug_dir)

    return result


def _add_id_tile(result, warp, cal, fname, col_idx, val_str, s1):
    cx, _ = cal["id"][f"{col_idx}_0"]
    x1 = max(0, int(round(cx - 34)))
    x2 = min(CANON_W, int(round(cx + 34)))
    crop = warp[130:435, x1:x2].copy()
    for d in range(10):
        bx, by = cal["id"][f"{col_idx}_{d}"]
        cv2.rectangle(crop, (int(round(bx - x1 - 10)), int(round(by - 130 - 5))),
                      (int(round(bx - x1 + 10)), int(round(by - 130 + 5))), (255, 0, 255), 1)
    lbl = f"{fname} ID-c{col_idx+1}={val_str} ({s1:.2f})"
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        result["tiles"].append((lbl, buf.tobytes()))


def _add_ans_tile(result, warp, cal, fname, q, picked, row_s, border):
    cx, cy_a = cal["ans"][f"{q}_A"]
    _, cy_d = cal["ans"][f"{q}_D"]
    x1 = max(0, int(round(cx - 32)))
    x2 = min(CANON_W, int(round(cx + 32)))
    y1 = max(0, int(round(cy_a - 30)))
    y2 = min(CANON_H, int(round(cy_d + 20)))
    crop = warp[y1:y2, x1:x2].copy()
    for oi, opt in enumerate("ABCD"):
        bx, by = cal["ans"][f"{q}_{opt}"]
        if row_s[oi] >= ANS_FILL_THRESH:
            col = (0, 200, 0)
        elif row_s[oi] >= ANS_BORDER_LO:
            col = (0, 140, 255)
        else:
            col = (190, 190, 190)
        cv2.rectangle(crop, (int(round(bx - x1 - 11)), int(round(by - y1 - 5))),
                      (int(round(bx - x1 + 11)), int(round(by - y1 + 5))), col, 1)
    btxt = ",".join(border) if border else "empty"
    lbl = f"{fname} Q{q}={picked or 'BLANK'} ({btxt})"
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        result["tiles"].append((lbl, buf.tobytes()))


def _save_full_debug(warp, cal, result, num_questions, id_digits_count, debug_dir):
    vis = warp.copy()
    sid = result["id"]
    for c in range(id_digits_count):
        for d in range(10):
            cx, cy = cal["id"][f"{c}_{d}"]
            is_pick = (c < len(sid) and sid[c] == str(d))
            col = (0, 200, 0) if is_pick else (210, 170, 210)
            cv2.rectangle(vis, (int(round(cx - 10)), int(round(cy - 5))),
                          (int(round(cx + 10)), int(round(cy + 5))), col, 2 if is_pick else 1)
    for q in range(1, num_questions + 1):
        picked = result["answers"].get(q, "")
        for opt in "ABCD":
            cx, cy = cal["ans"][f"{q}_{opt}"]
            is_pick = opt in picked
            col = (0, 200, 0) if is_pick else (210, 210, 210)
            cv2.rectangle(vis, (int(round(cx - 11)), int(round(cy - 5))),
                          (int(round(cx + 11)), int(round(cy + 5))), col, 2 if is_pick else 1)
    max_y = 800 if num_questions <= 40 else CANON_H
    out = os.path.join(debug_dir, os.path.splitext(result["file"])[0] + "_标注.jpg")
    cv2.imencode(".jpg", vis[:max_y, :], [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(out)


def save_review_sheet(results, out_path):
    """将所有临界/空涂/疑多涂的局部截图拼成一张汇总复核图。"""
    tiles = []
    for r in results:
        for lbl, jpg_bytes in r.get("tiles", []):
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            crop = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if crop is not None:
                tiles.append((f"[{r['id'] or 'NO_ID'}] {lbl}", crop))

    if not tiles:
        if os.path.exists(out_path):
            os.remove(out_path)
        return 0

    tw, th = 270, 210
    cols_n = min(4, len(tiles))
    rows_n = (len(tiles) + cols_n - 1) // cols_n
    canvas = np.full((rows_n * th + 20, cols_n * tw + 20, 3), 248, dtype=np.uint8)

    for idx, (lbl, crop) in enumerate(tiles):
        r, c = divmod(idx, cols_n)
        x0, y0 = 10 + c * tw, 10 + r * th
        ch, cw = crop.shape[:2]
        sc = min((tw - 20) / cw, (th - 48) / ch)
        resized = cv2.resize(crop, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_AREA)
        rh, rw = resized.shape[:2]
        canvas[y0 + 38:y0 + 38 + rh, x0 + (tw - rw) // 2:x0 + (tw - rw) // 2 + rw] = resized
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + tw - 4, y0 + th - 4), (190, 190, 190), 1)
        parts = lbl.split(" ", 2)
        line1 = " ".join(parts[:2])
        line2 = parts[2] if len(parts) > 2 else ""
        cv2.putText(canvas, line1[:34], (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2[:38], (x0 + 6, y0 + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 45, 20), 1, cv2.LINE_AA)

    cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(out_path)
    return len(tiles)


def write_outputs(results, num_questions, out_xlsx):
    out_csv = os.path.splitext(out_xlsx)[0] + ".csv"
    headers = ["序号", "学号", "照片文件"] + [str(i) for i in range(1, num_questions + 1)] + ["状态", "备注"]

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for idx, r in enumerate(results, 1):
            row = [idx, r["id"], r["file"]] + [r["answers"].get(q, "") for q in range(1, num_questions + 1)]
            row += [r["status"], "；".join(r["notes"])]
            w.writerow(row)

    wb = Workbook()
    ws = wb.active
    ws.title = "识别原始数据"
    ws.append(headers)
    head_fill = PatternFill("solid", fgColor="1F4E78")
    head_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center")
    for c in range(1, len(headers) + 1):
        cell = ws.cell(1, c)
        cell.fill = head_fill
        cell.font = head_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    fill_bad = PatternFill("solid", fgColor="FFF2CC")
    fill_fail = PatternFill("solid", fgColor="FCE4D6")
    for idx, r in enumerate(results, 1):
        row = [idx, r["id"], r["file"]] + [r["answers"].get(q, "") for q in range(1, num_questions + 1)]
        row += [r["status"], "；".join(r["notes"])]
        ws.append(row)
        rr = idx + 1
        for c in range(1, len(headers) + 1):
            cell = ws.cell(rr, c)
            cell.alignment = center if c != len(headers) else Alignment(vertical="center", wrap_text=True)
            cell.border = border
            cell.font = Font(size=10)
            if c == 2:
                cell.number_format = "@"
            if r["status"] == "待核验":
                cell.fill = fill_bad
            elif r["status"] == "失败":
                cell.fill = fill_fail

    widths = {1: 6, 2: 14, 3: 22}
    for c in range(4, 4 + num_questions):
        widths[c] = 5.2
    widths[len(headers) - 1] = 10
    widths[len(headers)] = 42
    for c, wd in widths.items():
        ws.column_dimensions[get_column_letter(c)].width = wd
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
    ws.row_dimensions[1].height = 26

    ws2 = wb.create_sheet("说明")
    notes = [
        ["项目", "内容"],
        ["输出范围", f"仅包含 学号（准考证号）+ 1-{num_questions} 题学生实际填涂字母，按学号升序排列；不含姓名、不含算分。"],
        ["识别原理", "静态印刷区 SIFT 特征 + MAGSAC 单应矩阵对齐到标准模板 → 固定坐标框采样（学号区用红通道去红框，答题区扣局部白纸背景）→ 单卡自适应归一化判定。"],
        ["复核方式", "绿框=已判定选涂，橙框=临界/擦痕，灰框=未涂。所有疑点项已自动汇总到同目录《待复核局部拼图.jpg》，扫一眼即可完成人工终核。"],
        ["去重规则", "传入多个目录或照片时自动按文件内容 MD5 去重；若不同照片出现相同学号，备注栏会自动标出“学号与其他照片重复”。"],
    ]
    for r in notes:
        ws2.append(r)
    ws2.column_dimensions["A"].width = 16
    ws2.column_dimensions["B"].width = 100
    for row in ws2.iter_rows(min_row=1, max_row=ws2.max_row, max_col=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = border
    for cell in ws2[1]:
        cell.fill = head_fill
        cell.font = head_font

    wb.save(out_xlsx)
    return out_csv


def collect_files(inputs):
    """收集一个或多个目录/文件中的所有图片，并按 MD5 自动去重。"""
    raw = []
    for inp in inputs:
        if os.path.isdir(inp):
            for f in sorted(os.listdir(inp)):
                if f.startswith("."):
                    continue
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                    raw.append(os.path.join(inp, f))
        elif os.path.isfile(inp):
            raw.append(inp)

    seen_md5 = {}
    unique = []
    skipped_dups = []
    for p in raw:
        h = file_md5(p)
        if h in seen_md5:
            skipped_dups.append((os.path.basename(p), os.path.basename(seen_md5[h])))
        else:
            seen_md5[h] = p
            unique.append(p)
    return unique, skipped_dups


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="机读答题卡批量识别工具（适配天津世纪斯腾 Y21178 105 题卡，输出学号 + 原始填涂表格）"
    )
    parser.add_argument("inputs", nargs="+",
                        help="一个或多个照片目录或图片文件路径")
    parser.add_argument("-o", "--output", default="识别结果.xlsx",
                        help="输出 Excel 路径（默认：当前目录/识别结果.xlsx，同时生成同名 .csv 与复核拼图）")
    parser.add_argument("-q", "--questions", type=int, default=40,
                        help="识别题数，范围 1-105（默认：40）")
    parser.add_argument("-s", "--single", type=int, default=0,
                        help="前 M 题为单选题（默认：0 不区分；若设为 30，则 1-30 题出现多涂会标为单选多涂）")
    parser.add_argument("--id-digits", type=int, default=9,
                        help="准考证号/学号位数，范围 1-9（默认：9）")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 4),
                        help="并行进程数（默认自动匹配 CPU 核数）")
    parser.add_argument("--debug", action="store_true",
                        help="为全部卡片保存整张标注图到 debug/ 目录")
    args = parser.parse_args()

    if not (1 <= args.questions <= 105):
        print("错误：--questions 必须在 1 到 105 之间")
        sys.exit(1)
    if not (0 <= args.single <= args.questions):
        print("错误：--single 必须在 0 到 --questions 之间")
        sys.exit(1)
    if not (1 <= args.id_digits <= 9):
        print("错误：--id-digits 必须在 1 到 9 之间")
        sys.exit(1)

    ref_path = os.path.join(base_dir, "assets", "template_ref.jpg")
    coords_path = os.path.join(base_dir, "assets", "template_coords.json")
    if not (os.path.exists(ref_path) and os.path.exists(coords_path)):
        print(f"缺少模板标定文件：{ref_path} 或 {coords_path}")
        sys.exit(1)

    out_xlsx = os.path.abspath(args.output)
    out_dir = os.path.dirname(out_xlsx)
    os.makedirs(out_dir, exist_ok=True)
    debug_dir = os.path.join(out_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)
    review_sheet = os.path.join(out_dir, "待复核局部拼图.jpg")

    files, skipped_dups = collect_files(args.inputs)
    if not files:
        print(f"未找到支持的图片文件：{args.inputs}")
        sys.exit(1)

    if skipped_dups:
        print(f"已自动跳过重复照片 {len(skipped_dups)} 张：" +
              "、".join(f"{a}(同{b})" for a, b in skipped_dups[:5]))

    t0 = time.time()
    workers = max(1, min(args.jobs, len(files)))
    tasks = [(f, args.questions, args.single, args.id_digits, debug_dir, args.debug) for f in files]

    results = []
    if workers == 1:
        _init_worker(ref_path, coords_path, args.questions)
        for t in tasks:
            results.append(process_one_card(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(ref_path, coords_path, args.questions)) as ex:
            for r in ex.map(process_one_card, tasks):
                results.append(r)

    id_counts = {}
    for r in results:
        if r["id"] and "?" not in r["id"]:
            id_counts[r["id"]] = id_counts.get(r["id"], 0) + 1
    for r in results:
        if r["id"] and id_counts.get(r["id"], 0) > 1:
            r["notes"].append("学号与其他照片重复")
            r["status"] = "待核验"

    results.sort(key=lambda r: (1 if (not r["id"] or "?" in r["id"]) else 0, r["id"], r["file"]))

    out_csv = write_outputs(results, args.questions, out_xlsx)
    n_tiles = save_review_sheet(results, review_sheet)
    elapsed = time.time() - t0

    n_ok = sum(1 for r in results if r["status"] == "OK")
    n_check = sum(1 for r in results if r["status"] == "待核验")
    n_fail = sum(1 for r in results if r["status"] == "失败")

    print("=" * 64)
    print(f"批跑完成：共 {len(results)} 张 | 耗时 {elapsed:.2f} 秒（{elapsed/len(results):.3f} 秒/张，{workers} 进程）")
    print(f"统计：OK {n_ok} 张 | 待核验 {n_check} 张 | 失败 {n_fail} 张 | 复核拼图项 {n_tiles} 处")
    print(f"输出表格：{out_xlsx}")
    print(f"CSV 文件：{out_csv}")
    if n_tiles:
        print(f"复核拼图：{review_sheet}")
    print("=" * 64)
    for r in results:
        if r["status"] != "OK":
            print(f"  [{r['status']}] {r['id'] or '-':9s}  {r['file']:18s} | {'；'.join(r['notes'])}")


if __name__ == "__main__":
    main()
