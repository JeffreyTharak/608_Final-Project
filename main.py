import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from comparison import (
    GRAPH_FILES,
    create_comparison_graphs,
    export_results,
    run_comparison as compute_comparison,
)


SUMMARY_COLUMNS = [
    ("method", "Method", 180),
    ("average_rate", "Average rate", 160),
    ("average_iterations", "Avg. iterations", 150),
    ("average_runtime_ms", "Avg. runtime (ms)", 150),
    ("average_gap_to_best", "Avg. rate gap", 160),
    ("windows_with_best_rate", "Best-rate windows", 170),
]

WINDOW_COLUMNS = [
    ("window", "Window", 75),
    ("sweep", "Sweep", 65),
    ("channel_count", "Channels", 75),
    ("frequency_start_ghz", "Start GHz", 90),
    ("frequency_end_ghz", "End GHz", 90),
    ("sqp_rate", "SQP rate", 105),
    ("waterfill_rate", "Water-fill rate", 115),
    ("pga_rate", "Gradient rate", 110),
    ("sqp_iterations", "SQP iters", 85),
    ("waterfill_bisection_iterations", "Water-fill iters", 110),
    ("pga_iterations", "Gradient iters", 105),
    ("sqp_runtime_ms", "SQP ms", 85),
    ("waterfill_runtime_ms", "Water-fill ms", 105),
    ("pga_runtime_ms", "Gradient ms", 100),
    ("sqp_power", "SQP power", 95),
    ("waterfill_power", "Water-fill power", 115),
    ("pga_power", "Gradient power", 105),
    ("all_methods_converged", "Converged", 90),
]

ALLOCATION_COLUMNS = [
    ("channel_in_window", "Channel", 100),
    ("frequency_ghz", "Frequency (GHz)", 140),
    ("channel_gain_cnr", "CNR", 130),
    ("method", "Method", 190),
    ("allocated_power", "Power (W)", 130),
]

CONVERGENCE_COLUMNS = [
    ("window", "Window", 75),
    ("sweep", "Sweep", 65),
    ("method", "Method", 170),
    ("iteration", "Iteration", 90),
    ("allocation_change_w", "Allocation change (W)", 155),
    ("step_measure", "Step measure", 190),
    ("step_value", "Step value", 125),
]


def _format_value(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _create_table(parent, height):
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, show="headings", height=height)
    vertical_scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    horizontal_scroll = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(
        yscrollcommand=vertical_scroll.set,
        xscrollcommand=horizontal_scroll.set,
    )
    tree.grid(row=0, column=0, sticky="nsew")
    vertical_scroll.grid(row=0, column=1, sticky="ns")
    horizontal_scroll.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


def _set_table_columns(tree, columns):
    keys = [key for key, _, _ in columns]
    tree.configure(columns=keys)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=65, stretch=True)


class ComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("WiFi 7 Power Allocation")
        self.root.geometry("1250x850")
        self.root.minsize(900, 650)

        self.results = None
        self.allocations = None
        self.summary = None
        self.convergence_history = None
        self.representative_window = None
        self.figures = {}
        self.graph_canvas = None
        self.progress_queue = queue.Queue()
        self.worker = None

        toolbar = ttk.Frame(root, padding=(12, 9))
        toolbar.pack(fill="x")
        ttk.Label(
            toolbar,
            text="WiFi 7 Power Allocation",
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        self.run_button = ttk.Button(
            toolbar,
            text="Run Comparison",
            command=self.run_comparison,
        )
        self.run_button.pack(side="right", padx=(8, 0))
        self.export_button = ttk.Button(
            toolbar,
            text="Export",
            command=self.export_results,
            state="disabled",
        )
        self.export_button.pack(side="right")

        self.status = tk.StringVar(value="Run the comparison to view results.")
        status_frame = ttk.Frame(root, padding=(12, 0, 12, 7))
        status_frame.pack(fill="x")
        ttk.Label(status_frame, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(status_frame, length=220, mode="determinate")
        self.progress.pack(side="right")

        summary_frame = ttk.Frame(root, padding=(10, 0, 10, 8))
        summary_frame.pack(fill="x")
        ttk.Label(
            summary_frame,
            text="Method summary  |  Same S11-derived CNR data  |  5 W budget",
        ).pack(anchor="w", pady=(0, 4))
        summary_table_frame, self.summary_tree = _create_table(
            summary_frame,
            height=3,
        )
        _set_table_columns(self.summary_tree, SUMMARY_COLUMNS)
        summary_table_frame.pack(fill="x")

        workspace = ttk.Frame(root, padding=(10, 0, 10, 10))
        workspace.pack(fill="both", expand=True)
        workspace.rowconfigure(0, weight=3, minsize=230)
        workspace.rowconfigure(1, weight=2, minsize=180)
        workspace.columnconfigure(0, weight=1)

        self._build_graph_panel(workspace)
        self._build_data_panel(workspace)

    def _build_graph_panel(self, parent):
        graph_panel = ttk.LabelFrame(parent, text="Graph", padding=8)
        graph_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        graph_panel.rowconfigure(1, weight=1)
        graph_panel.columnconfigure(0, weight=1)

        controls = ttk.Frame(graph_panel)
        controls.grid(row=0, column=0, sticky="w", pady=(0, 5))
        ttk.Label(controls, text="Show:").pack(side="left")
        self.graph_choice = tk.StringVar(value=next(iter(GRAPH_FILES)))
        self.graph_selector = ttk.Combobox(
            controls,
            textvariable=self.graph_choice,
            values=list(GRAPH_FILES),
            state="disabled",
            width=34,
        )
        self.graph_selector.pack(side="left", padx=(6, 0))
        self.graph_selector.bind("<<ComboboxSelected>>", self.show_graph)

        self.graph_area = ttk.Frame(graph_panel)
        self.graph_area.grid(row=1, column=0, sticky="nsew")
        self.graph_placeholder = ttk.Label(
            self.graph_area,
            text="Graphs will appear here after the comparison runs.",
        )
        self.graph_placeholder.pack(expand=True)

    def _build_data_panel(self, parent):
        data_panel = ttk.LabelFrame(parent, text="Data", padding=8)
        data_panel.grid(row=1, column=0, sticky="nsew")
        data_panel.rowconfigure(1, weight=1)
        data_panel.columnconfigure(0, weight=1)

        controls = ttk.Frame(data_panel)
        controls.grid(row=0, column=0, sticky="w", pady=(0, 5))
        ttk.Label(controls, text="Show:").pack(side="left")
        self.data_view = tk.StringVar(value="Window results")
        self.data_selector = ttk.Combobox(
            controls,
            textvariable=self.data_view,
            values=(
                "Window results",
                "Channel allocations",
                "Convergence trace",
            ),
            state="disabled",
            width=22,
        )
        self.data_selector.pack(side="left", padx=(6, 12))
        self.data_selector.bind("<<ComboboxSelected>>", self.show_data)

        ttk.Label(controls, text="Window:").pack(side="left")
        self.window_choice = tk.StringVar()
        self.window_selector = ttk.Combobox(
            controls,
            textvariable=self.window_choice,
            state="disabled",
            width=9,
        )
        self.window_selector.pack(side="left", padx=(6, 0))
        self.window_selector.bind(
            "<<ComboboxSelected>>",
            self.show_window_allocations,
        )

        table_frame, self.data_tree = _create_table(data_panel, height=8)
        table_frame.grid(row=1, column=0, sticky="nsew")
        _set_table_columns(self.data_tree, WINDOW_COLUMNS)

    def _clear_results(self):
        self.results = None
        self.allocations = None
        self.summary = None
        self.convergence_history = None
        self.representative_window = None
        self.figures = {}
        self.export_button.configure(state="disabled")
        self.graph_selector.configure(state="disabled")
        self.data_selector.configure(state="disabled")
        self.window_selector.configure(state="disabled", values=[])
        self.window_choice.set("")
        self.graph_canvas = None
        for tree in (self.summary_tree, self.data_tree):
            tree.delete(*tree.get_children())
        if self.graph_area.winfo_children():
            for widget in self.graph_area.winfo_children():
                widget.destroy()
        self.graph_placeholder = ttk.Label(
            self.graph_area,
            text="Graphs will appear here after the comparison runs.",
        )
        self.graph_placeholder.pack(expand=True)

    def run_comparison(self):
        if self.worker is not None:
            return
        self._clear_results()
        self.run_button.configure(state="disabled")
        self.status.set("Calculating comparison...")
        self.progress.configure(maximum=1, value=0)
        self.worker = threading.Thread(
            target=self._comparison_worker,
            daemon=True,
        )
        self.worker.start()
        self.root.after(100, self._check_comparison)

    def _comparison_worker(self):
        try:
            result = compute_comparison(
                progress_callback=lambda completed, total: self.progress_queue.put(
                    ("progress", completed, total)
                )
            )
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            self.progress_queue.put(("error", str(error)))
        else:
            self.progress_queue.put(("complete", result))

    def _check_comparison(self):
        while True:
            try:
                update = self.progress_queue.get_nowait()
            except queue.Empty:
                break

            if update[0] == "progress":
                _, completed, total = update
                self.progress.configure(maximum=total, value=completed)
                self.status.set(f"Calculating comparison... {completed}/{total} windows")
            elif update[0] == "error":
                self.worker = None
                self.run_button.configure(state="normal")
                self._clear_results()
                self.status.set("Comparison failed.")
                messagebox.showerror(
                    "Comparison failed",
                    update[1],
                    parent=self.root,
                )
                return
            else:
                self.worker = None
                self._complete_comparison(*update[1])
                return

        if self.worker is not None:
            self.root.after(100, self._check_comparison)

    def _complete_comparison(
        self,
        results,
        allocations,
        summary,
        convergence_history,
        representative_window,
    ):
        self.results = results
        self.allocations = allocations
        self.summary = summary
        self.convergence_history = convergence_history
        self.representative_window = representative_window
        self.figures = create_comparison_graphs(
            results,
            allocations,
            summary,
            convergence_history,
            representative_window,
        )
        self._populate_summary()
        self.graph_selector.configure(state="readonly")
        self.graph_choice.set(next(iter(self.figures)))
        self.show_graph()

        self.data_selector.configure(state="readonly")
        self.window_selector.configure(
            state="disabled",
            values=[str(window) for window in self.results["window"]],
        )
        self.window_choice.set(str(self.results.iloc[0]["window"]))
        self.show_data()
        self.run_button.configure(state="normal")
        self.export_button.configure(state="normal")

        converged_windows = self.results[
            ["sqp_converged", "waterfill_converged", "pga_converged"]
        ].all(axis=1).sum()
        self.status.set(
            f"{len(self.results)} windows complete; "
            f"{converged_windows} converged for all methods. "
            f"Convergence trace: window {self.representative_window}. "
            "Results are in memory until you export."
        )

    def _populate_summary(self):
        for method, row in self.summary.iterrows():
            self.summary_tree.insert(
                "",
                "end",
                values=[
                    method,
                    _format_value(row["average_rate"]),
                    _format_value(row["average_iterations"]),
                    _format_value(row["average_runtime_ms"]),
                    _format_value(row["average_gap_to_best"]),
                    _format_value(row["windows_with_best_rate"]),
                ],
            )

    def show_data(self, _event=None):
        if self.results is None:
            return
        if self.data_view.get() == "Channel allocations":
            _set_table_columns(self.data_tree, ALLOCATION_COLUMNS)
            self.window_selector.configure(state="readonly")
            self.show_window_allocations()
            return
        if self.data_view.get() == "Convergence trace":
            self.window_selector.configure(state="disabled")
            _set_table_columns(self.data_tree, CONVERGENCE_COLUMNS)
            columns = [column for column, _, _ in CONVERGENCE_COLUMNS]
            self._fill_table(
                self.data_tree,
                self.convergence_history[columns],
            )
            return

        self.window_selector.configure(state="disabled")
        _set_table_columns(self.data_tree, WINDOW_COLUMNS)
        window_data = self.results.copy()
        window_data["all_methods_converged"] = window_data[
            ["sqp_converged", "waterfill_converged", "pga_converged"]
        ].all(axis=1)
        columns = [column for column, _, _ in WINDOW_COLUMNS]
        self._fill_table(self.data_tree, window_data[columns])

    def show_window_allocations(self, _event=None):
        if (
            self.allocations is None
            or self.data_view.get() != "Channel allocations"
            or not self.window_choice.get()
        ):
            return
        window = int(self.window_choice.get())
        rows = self.allocations[self.allocations["window"] == window]
        columns = [column for column, _, _ in ALLOCATION_COLUMNS]
        self._fill_table(self.data_tree, rows[columns])

    @staticmethod
    def _fill_table(tree, data):
        tree.delete(*tree.get_children())
        for row in data.itertuples(index=False, name=None):
            tree.insert(
                "",
                "end",
                values=[_format_value(value) for value in row],
            )

    def show_graph(self, _event=None):
        if not self.figures:
            return
        if self.graph_placeholder is not None:
            self.graph_placeholder.destroy()
            self.graph_placeholder = None
        if self.graph_canvas is not None:
            self.graph_canvas.get_tk_widget().destroy()
        self.graph_canvas = FigureCanvasTkAgg(
            self.figures[self.graph_choice.get()],
            master=self.graph_area,
        )
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(fill="both", expand=True)

    def export_results(self):
        if self.results is None:
            return
        directory = filedialog.askdirectory(
            parent=self.root,
            title="Choose export folder",
            mustexist=True,
        )
        if not directory:
            return

        output_files = [
            Path(directory) / "method_comparison_results.csv",
            Path(directory) / "method_allocation_results.csv",
            Path(directory) / "method_comparison_summary.csv",
            Path(directory) / "method_convergence_history.csv",
            *(Path(directory) / filename for filename in GRAPH_FILES.values()),
        ]
        existing_files = [path.name for path in output_files if path.exists()]
        if existing_files and not messagebox.askyesno(
            "Overwrite existing files?",
            "These files will be replaced:\n\n" + "\n".join(existing_files),
            parent=self.root,
        ):
            return
        try:
            paths = export_results(
                directory,
                self.results,
                self.allocations,
                self.summary,
                self.convergence_history,
                self.figures,
            )
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("Export failed", str(error), parent=self.root)
            return
        self.status.set(f"Exported results to {directory}")
        messagebox.showinfo(
            "Export complete",
            f"Exported {len(paths)} files.",
            parent=self.root,
        )


def main():
    root = tk.Tk()
    ComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
