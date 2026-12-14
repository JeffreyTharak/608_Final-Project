from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from comparison import GRAPH_FILES, export_results, run_comparison


def _format_value(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _create_table(parent, columns, height=18):
    frame = ttk.Frame(parent)
    keys = [column[0] for column in columns]
    tree = ttk.Treeview(frame, columns=keys, show="headings", height=height)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=70, stretch=True)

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


class ComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("WiFi 7 Power Allocation Comparison")
        self.root.geometry("1280x820")
        self.root.minsize(900, 600)

        self.results = None
        self.allocations = None
        self.summary = None
        self.figures = {}
        self.graph_canvas = None

        toolbar = ttk.Frame(root, padding=(12, 10))
        toolbar.pack(fill="x")
        ttk.Label(
            toolbar,
            text="WiFi 7 Power Allocation Comparison",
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
            text="Export Results",
            command=self.export_results,
            state="disabled",
        )
        self.export_button.pack(side="right")

        self.status = tk.StringVar(
            value="Select Run Comparison to calculate results. Nothing is saved automatically."
        )
        ttk.Label(root, textvariable=self.status, padding=(12, 0, 12, 8)).pack(
            fill="x"
        )

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.summary_tab = ttk.Frame(self.notebook, padding=12)
        self.window_tab = ttk.Frame(self.notebook, padding=12)
        self.allocation_tab = ttk.Frame(self.notebook, padding=12)
        self.graph_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.summary_tab, text="Summary")
        self.notebook.add(self.window_tab, text="Window Data")
        self.notebook.add(self.allocation_tab, text="Channel Allocations")
        self.notebook.add(self.graph_tab, text="Graphs")

        self._build_summary_tab()
        self._build_window_tab()
        self._build_allocation_tab()
        self._build_graph_tab()

    def _build_summary_tab(self):
        ttk.Label(
            self.summary_tab,
            text=(
                "S11 is converted to CNR using an assumed noise power of 0.01. "
                "All methods receive the same windows and 5 W total power budget."
            ),
            wraplength=950,
        ).pack(anchor="w", pady=(0, 10))
        columns = [
            ("method", "Method", 190),
            ("average_rate", "Average rate (bits/s/Hz)", 210),
            ("average_iterations", "Average iterations", 160),
            ("average_gap_to_best", "Average gap to best", 180),
            ("windows_with_best_rate", "Windows with best rate", 190),
        ]
        frame, self.summary_tree = _create_table(self.summary_tab, columns, height=8)
        frame.pack(fill="x", expand=False)

    def _build_window_tab(self):
        columns = [
            ("window", "Window", 75),
            ("sweep", "Sweep", 65),
            ("channel_count", "Channels", 75),
            ("frequency_start_ghz", "Start GHz", 95),
            ("frequency_end_ghz", "End GHz", 95),
            ("sqp_rate", "SQP rate", 110),
            ("waterfill_rate", "Water-fill rate", 125),
            ("pga_rate", "Gradient rate", 115),
            ("sqp_iterations", "SQP iters", 90),
            ("waterfill_bisection_iterations", "Water-fill iters", 120),
            ("pga_iterations", "Gradient iters", 115),
            ("sqp_power", "SQP power (W)", 110),
            ("waterfill_power", "Water-fill power (W)", 135),
            ("pga_power", "Gradient power (W)", 125),
            ("all_methods_converged", "All converged", 105),
        ]
        frame, self.window_tree = _create_table(self.window_tab, columns)
        frame.pack(fill="both", expand=True)

    def _build_allocation_tab(self):
        selector = ttk.Frame(self.allocation_tab)
        selector.pack(fill="x", pady=(0, 8))
        ttk.Label(selector, text="Window:").pack(side="left")
        self.window_choice = tk.StringVar()
        self.window_selector = ttk.Combobox(
            selector,
            textvariable=self.window_choice,
            state="readonly",
            width=12,
        )
        self.window_selector.pack(side="left", padx=(8, 0))
        self.window_selector.bind(
            "<<ComboboxSelected>>",
            self.show_window_allocations,
        )
        columns = [
            ("channel_in_window", "Channel", 100),
            ("frequency_ghz", "Frequency (GHz)", 150),
            ("channel_gain_cnr", "CNR", 150),
            ("method", "Method", 220),
            ("allocated_power", "Allocated power (W)", 190),
        ]
        frame, self.allocation_tree = _create_table(
            self.allocation_tab,
            columns,
            height=16,
        )
        frame.pack(fill="both", expand=True)

    def _build_graph_tab(self):
        selector = ttk.Frame(self.graph_tab)
        selector.pack(fill="x", pady=(0, 8))
        ttk.Label(selector, text="Graph:").pack(side="left")
        self.graph_choice = tk.StringVar(value=next(iter(GRAPH_FILES)))
        self.graph_selector = ttk.Combobox(
            selector,
            textvariable=self.graph_choice,
            values=list(GRAPH_FILES),
            state="disabled",
            width=38,
        )
        self.graph_selector.pack(side="left", padx=(8, 0))
        self.graph_selector.bind("<<ComboboxSelected>>", self.show_graph)
        self.graph_area = ttk.Frame(self.graph_tab)
        self.graph_area.pack(fill="both", expand=True)
        self.graph_placeholder = ttk.Label(
            self.graph_area,
            text="Run the comparison to display graphs.",
        )
        self.graph_placeholder.pack(expand=True)

    def _clear_results(self):
        self.results = None
        self.allocations = None
        self.summary = None
        self.figures = {}
        self.export_button.configure(state="disabled")
        self.graph_selector.configure(state="disabled")
        self.window_selector.configure(values=[])
        self.window_choice.set("")
        for tree in (
            self.summary_tree,
            self.window_tree,
            self.allocation_tree,
        ):
            tree.delete(*tree.get_children())
        if self.graph_canvas is not None:
            self.graph_canvas.get_tk_widget().destroy()
            self.graph_canvas = None
        self.graph_placeholder.pack(expand=True)

    def run_comparison(self):
        self._clear_results()
        self.status.set("Calculating comparison from the WiFi 7 dataset...")
        self.root.update_idletasks()
        try:
            (
                self.results,
                self.allocations,
                self.summary,
                self.figures,
            ) = run_comparison()
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            self._clear_results()
            self.status.set("Comparison failed. See the error message.")
            messagebox.showerror("Comparison failed", str(error), parent=self.root)
            return

        self._populate_summary()
        self._populate_window_data()
        self.window_selector.configure(
            values=[str(window) for window in self.results["window"]]
        )
        if len(self.results):
            self.window_choice.set(str(self.results.iloc[0]["window"]))
            self.show_window_allocations()

        self.graph_placeholder.pack_forget()
        self.graph_selector.configure(state="readonly")
        self.graph_choice.set(next(iter(self.figures)))
        self.show_graph()
        self.export_button.configure(state="normal")
        self.notebook.select(self.summary_tab)

        converged_count = self.results[
            ["sqp_converged", "waterfill_converged", "pga_converged"]
        ].all(axis=1).sum()
        self.status.set(
            f"Loaded {len(self.allocations) // 3} WiFi 7 samples across "
            f"{len(self.results)} windows. "
            f"{converged_count} windows converged for all methods. "
            "Results are in memory; nothing has been saved."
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
                    _format_value(row["average_gap_to_best"]),
                    _format_value(row["windows_with_best_rate"]),
                ],
            )

    def _populate_window_data(self):
        window_data = self.results.copy()
        window_data["all_methods_converged"] = window_data[
            ["sqp_converged", "waterfill_converged", "pga_converged"]
        ].all(axis=1)
        columns = [column for column in self.window_tree["columns"]]
        for row in window_data[columns].itertuples(index=False, name=None):
            self.window_tree.insert(
                "",
                "end",
                values=[_format_value(value) for value in row],
            )

    def show_window_allocations(self, _event=None):
        if self.allocations is None or not self.window_choice.get():
            return
        window = int(self.window_choice.get())
        rows = self.allocations[self.allocations["window"] == window]
        self.allocation_tree.delete(*self.allocation_tree.get_children())
        columns = [column for column in self.allocation_tree["columns"]]
        for row in rows[columns].itertuples(index=False, name=None):
            self.allocation_tree.insert(
                "",
                "end",
                values=[_format_value(value) for value in row],
            )

    def show_graph(self, _event=None):
        if not self.figures:
            return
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
            title="Choose where to export comparison results",
            mustexist=True,
        )
        if not directory:
            return
        output_files = [
            Path(directory) / "method_comparison_results.csv",
            Path(directory) / "method_allocation_results.csv",
            Path(directory) / "method_comparison_summary.csv",
            *(
                Path(directory) / filename
                for filename in GRAPH_FILES.values()
            ),
        ]
        existing_files = [path.name for path in output_files if path.exists()]
        if existing_files and not messagebox.askyesno(
            "Overwrite existing exports?",
            "These files already exist and will be replaced:\n\n"
            + "\n".join(existing_files),
            parent=self.root,
        ):
            return
        try:
            paths = export_results(
                directory,
                self.results,
                self.allocations,
                self.summary,
                self.figures,
            )
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("Export failed", str(error), parent=self.root)
            return
        self.status.set(f"Exported results to {directory}")
        messagebox.showinfo(
            "Export complete",
            f"Exported {len(paths)} files to:\n{directory}",
            parent=self.root,
        )


def main():
    root = tk.Tk()
    ComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
