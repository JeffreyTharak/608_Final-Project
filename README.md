# 608_Final-Project
# WiFi 7 Power Allocation Comparison

This program compares three methods for allocating transmit power across
channels:

- **SQP:** sequential quadratic programming (`Method1/method1.py`)
- **Water-filling:** bisection-based water-filling (`Method2/water_filling.py`)
- **Projected gradient:** projected gradient ascent
  (`Method3/projected_gradient.py`)

All methods use the WiFi 7 measurements in `data/dataset_WIFI7.csv` and optimize
the same sum-rate objective under non-negative power and a 5 W total budget.
The program converts S11 measurements to CNR using an assumed noise power of
0.01. Frequency sweeps are processed separately in windows of seven or eight
samples.

## Run the program (Windows)

1. Install Python 3 if it is not already installed. Use a Python installation
   that includes **Tkinter**.
2. Open **PowerShell** and change to the project folder (the folder containing
   `main.py`). For example:

   ```powershell
   cd "C:\path\to\608_Final-Project-main"
   ```

3. Install the required Python packages:

   ```powershell
   py -3 -m pip install numpy pandas matplotlib
   ```

4. Launch the program:

   ```powershell
   py -3 main.py
   ```

   If `py` is not recognized, use `python` instead:

   ```powershell
   python main.py
   ```

## Use the interface

1. Click **Run Comparison** and wait for the progress indicator to finish.
2. Use the **Graph** dropdown to compare rate, CNR, power allocation, budget
   use, iterations, and runtime.
3. Use the **Data** dropdown to view per-window results, channel allocations,
   or the recorded convergence trace. The trace is recorded for the window
   whose mean CNR is closest to the dataset median; when viewing allocations,
   select a window.
4. To keep results, click **Export** and choose a destination folder. This saves
   four CSV tables and ten PNG graphs, including the complete per-iteration
   trace for the representative window. **No result files are saved unless
   you export them.**

The convergence graph records the Euclidean change in power allocation at each
iteration. The step-size graph records each method's own step measure: SQP's
accepted line-search factor, projected gradient's fixed \(1/L\) step, and
water-filling's bisection interval width. These measures have different
meanings and units, so compare their trends rather than interpreting them as
equivalent step sizes.

Runtime varies with computer speed and other running programs, so treat it as
an approximate comparison. The S11-to-CNR conversion is a model assumption;
these results are not direct measurements of WiFi throughput.
