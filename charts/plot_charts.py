import csv
import os
import shutil
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 11,
    }
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(OUT_DIR, "data")
REPORT_FIG_DIR = os.path.normpath(os.path.join(OUT_DIR, "..", "report", "figures"))


def read_csv_cols(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def save_chart(filename, copy_to_report=False):
    out_path = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    if copy_to_report and os.path.isdir(REPORT_FIG_DIR):
        shutil.copy2(out_path, os.path.join(REPORT_FIG_DIR, filename))


# 1. Execution time & Speedup vs N (from table2_exec_time.csv)
t2 = read_csv_cols("table2_exec_time.csv")
nodes = [int(r["N"]) for r in t2]
t_cpu = [float(r["t_cpu"]) for r in t2]
tbb_reg = [float(r["TBB_reg"]) for r in t2]
tbb_blk = [float(r["TBB_blk"]) for r in t2]
omp_reg = [float(r["OMP_reg"]) for r in t2]
omp_blk = [float(r["OMP_blk"]) for r in t2]
dag_rows = read_csv_cols("dag_coarsened_b16.csv")
dag_coarse = [float(r["DAG_Coarse_G4_s"]) for r in dag_rows[: len(nodes)]]
x_idx = range(len(nodes))

# Figure 3: N = 256..4096
plt.figure(figsize=(8.8, 5.2))
plt.plot(
    x_idx,
    t_cpu,
    marker="s",
    linewidth=2.2,
    linestyle="--",
    color="gray",
    label="Tuần tự",
)
plt.plot(x_idx, tbb_reg, marker="o", linewidth=2, label="TBB song song")
plt.plot(x_idx, tbb_blk, marker="^", linewidth=2.2, label="TBB chia khối")
plt.plot(x_idx, dag_coarse, marker="D", linewidth=2.2, label="TBB chia khối 2 pha")
plt.xticks(x_idx, [str(n) for n in nodes])
plt.xlabel("Số đỉnh đồ thị (N)")
plt.ylabel("Thời gian thực thi [giây]")
plt.title("Hình 3: Thời gian thực thi theo N (8 luồng, b = 16)")
plt.legend(loc="upper left")
save_chart("figure3_execution_time.png", copy_to_report=True)

plt.figure(figsize=(8.5, 5.2))
plt.plot(
    x_idx,
    [c / r for c, r in zip(t_cpu, tbb_reg)],
    marker="o",
    linewidth=2,
    label="TBB song song thường",
)
plt.plot(
    x_idx,
    [c / b for c, b in zip(t_cpu, tbb_blk)],
    marker="^",
    linewidth=2.2,
    label="TBB song song chia khối",
)
plt.plot(
    x_idx,
    [c / r for c, r in zip(t_cpu, omp_reg)],
    marker="x",
    linewidth=1.8,
    linestyle="-.",
    label="OpenMP song song thường",
)
plt.plot(
    x_idx,
    [c / b for c, b in zip(t_cpu, omp_blk)],
    marker="d",
    linewidth=1.8,
    linestyle="-.",
    label="OpenMP song song chia khối",
)
plt.xticks(x_idx, [str(n) for n in nodes])
plt.ylim(0, 6.0)
plt.xlabel("Số đỉnh đồ thị (N)")
plt.ylabel("Hệ số tăng tốc (t_cpu / t_parallel)")
plt.title("Hệ số tăng tốc so với bản Tuần tự (8 luồng, b = 16)")
plt.legend()
save_chart("speedup_vs_n.png")

# 2. Thread scaling (from thread_scaling.csv)
keep_threads = {1, 4, 8, 12, 14, 16}
ts = [r for r in read_csv_cols("thread_scaling.csv") if int(r["Threads"]) in keep_threads]
threads = [int(r["Threads"]) for r in ts]
spd_reg = [float(r["Spd_reg"]) for r in ts]
spd_blk = [float(r["Spd_blk"]) for r in ts]
ts_dag = [r for r in read_csv_cols("thread_scaling_dag.csv") if int(r["Threads"]) in keep_threads]
spd_2pha = [float(r["Spd_2pha"]) for r in ts_dag]

plt.figure(figsize=(8.8, 5.2))
plt.plot(
    threads, spd_reg, marker="o", linewidth=2.2, label="TBB song song"
)
plt.plot(threads, spd_blk, marker="^", linewidth=2.2, label="TBB chia khối")
plt.plot(
    threads,
    spd_2pha,
    marker="D",
    linewidth=2.4,
    label="TBB chia khối 2 pha",
)
plt.annotate(
    f"{spd_2pha[-3]:.2f}x",
    (threads[-3], spd_2pha[-3]),
    textcoords="offset points",
    xytext=(0, 8),
    ha="center",
    fontsize=8.5,
    color="#2ca02c",
    fontweight="bold",
)
plt.annotate(
    f"{spd_2pha[-1]:.2f}x",
    (threads[-1], spd_2pha[-1]),
    textcoords="offset points",
    xytext=(-4, 8),
    ha="center",
    fontsize=8.5,
    color="#2ca02c",
    fontweight="bold",
)
plt.xticks(threads)
plt.ylim(0.5, 8.6)
plt.xlabel("Số luồng (Threads)")
plt.ylabel("Hệ số tăng tốc (Speedup)")
plt.title("Hình 4: Hệ số tăng tốc theo số luồng (N = 2048, b = 16)")
plt.legend(loc="upper left")
save_chart("figure4_thread_scaling.png", copy_to_report=True)

# 3. Optimal block size on 8 threads (from block_size_8t.csv)
bs8 = read_csv_cols("block_size_8t.csv")
block_sizes = [int(r["BlockSize"]) for r in bs8]
bx_idx = range(len(block_sizes))
spd_2048_8t = [float(r["Spd2048"]) for r in bs8]
spd_4096_8t = [float(r["Spd4096"]) for r in bs8]

plt.figure(figsize=(8.8, 5.2))
plt.plot(bx_idx, spd_2048_8t, marker="o", linewidth=2.2, label="N = 2048")
plt.plot(bx_idx, spd_4096_8t, marker="^", linewidth=2.2, label="N = 4096")
plt.xticks(bx_idx, [str(b) for b in block_sizes])
plt.ylim(0.5, 5.4)
plt.xlabel("Kích thước khối (Block size b)")
plt.ylabel("Hệ số tăng tốc (t_cpu / t_blocked)")
plt.title("Hình 5: Hệ số tăng tốc theo kích thước khối (TBB chia khối, 8 luồng)")
plt.legend()
save_chart("figure5_optimal_block_size.png", copy_to_report=True)

# 4. Optimal block size on 16 threads (from block_size_16t.csv)
bs16 = read_csv_cols("block_size_16t.csv")
spd_2048_16t = [float(r["Spd2048"]) for r in bs16]
spd_4096_16t = [float(r["Spd4096"]) for r in bs16]

plt.figure(figsize=(8.8, 5.2))
plt.plot(bx_idx, spd_2048_16t, marker="o", linewidth=2.2, label="N = 2048")
plt.plot(bx_idx, spd_4096_16t, marker="^", linewidth=2.2, label="N = 4096")
plt.xticks(bx_idx, [str(b) for b in block_sizes])
plt.ylim(0.5, 7.6)
plt.xlabel("Kích thước khối (Block size b)")
plt.ylabel("Hệ số tăng tốc (t_cpu / t_blocked)")
plt.title("Hình 6: Hệ số tăng tốc theo kích thước khối (TBB chia khối, 16 luồng)")
plt.legend()
save_chart("figure5_optimal_block_size_16t.png", copy_to_report=True)

# 5. Coarsened DAG comparison (from dag_coarsened_b16.csv)
dag_rows = read_csv_cols("dag_coarsened_b16.csv")
dag_coarse = [float(r["DAG_Coarse_G4_s"]) for r in dag_rows[: len(nodes)]]

plt.figure(figsize=(8.8, 5.2))
plt.plot(
    x_idx,
    [c / b for c, b in zip(t_cpu, tbb_blk)],
    marker="s",
    linewidth=2,
    label="TBB chia khối gốc (3 barrier)",
)
plt.plot(
    x_idx,
    [c / g for c, g in zip(t_cpu, dag_coarse)],
    marker="D",
    linewidth=2.4,
    label="TBB Coarsened DAG (G = 4)",
)
plt.xticks(x_idx, [str(n) for n in nodes])
plt.ylim(2.0, 6.5)
plt.xlabel("Số đỉnh đồ thị (N)")
plt.ylabel("Hệ số tăng tốc so với Tuần tự (t_cpu / t_parallel)")
plt.title("Tối ưu lập lịch DAG bằng gom cụm G=4 (8 luồng, b = 16)")
plt.legend()
save_chart("dag_coarsened_b16_comparison.png")

plt.figure(figsize=(8.8, 5.2))
plt.plot(x_idx, tbb_blk, marker="s", linewidth=2, label="TBB chia khối gốc (3 barrier)")
plt.plot(
    x_idx, dag_coarse, marker="D", linewidth=2.4, label="TBB Coarsened DAG (G = 4)"
)
plt.xticks(x_idx, [str(n) for n in nodes])
plt.xlabel("Số đỉnh đồ thị (N)")
plt.ylabel("Thời gian thực thi [giây]")
plt.title("Thời gian thực thi: TBB gốc vs Coarsened DAG G=4 (8 luồng, b = 16)")
plt.legend()
save_chart("dag_coarsened_b16_time.png")

# 6. Group size G sweep for 2-phase Blocked FW (from group_size_8t.csv)
gs_path = os.path.join(DATA_DIR, "group_size_8t.csv")
if os.path.exists(gs_path):
    gs_rows = read_csv_cols("group_size_8t.csv")
    g_vals = [int(r["G"]) for r in gs_rows]
    g_times = [float(r["Time_s"]) for r in gs_rows]
    gx_idx = range(len(g_vals))

    plt.figure(figsize=(8.8, 5.0))
    plt.plot(
        gx_idx,
        g_times,
        marker="D",
        linewidth=2.4,
        color="#2ca02c",
        label="TBB chia khối 2 pha",
    )
    for i, tval in enumerate(g_times):
        plt.annotate(
            f"{tval:.2f} s",
            (i, tval),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color="#2ca02c",
            fontweight="bold",
        )
    plt.xticks(gx_idx, [str(g) for g in g_vals])
    plt.ylim(min(g_times) * 0.85, max(g_times) * 1.15)
    plt.xlabel("Kích thước nhóm khối (G)")
    plt.ylabel("Thời gian thực thi [giây]")
    plt.title("Hình 7: Thời gian thực thi theo kích thước nhóm khối G (N = 2048, b = 16, 8 luồng)")
    plt.legend()
    save_chart("figure7_group_size.png", copy_to_report=True)

print("All charts generated from CSVs in", DATA_DIR)
