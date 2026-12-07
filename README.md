# Compute Explorer

An interactive mathematical calculator for single-GPU inference, by Vivek Dhandha. Choose a chip and a language model, adjust the workload, and trace a generated token to its time, memory, energy and cost. The model draws primarily on [How to Scale Your Model](https://jax-ml.github.io/scaling-book/).

## Open the calculator

Open `index.html` in a modern browser. The complete app runs offline. No installation, GPU or server is required. Source links open external reference pages only when selected.

Start with the default four requests and choose **Pin for comparison** beside the workload inputs. Double the batch to eight and select **View comparison**. Compare the time to first token with the average interval between later tokens. Open **Where the GPU spends time** to inspect the arithmetic and data transfer behind either phase.

## Build and verify

Use Node.js 18 or later and an installed Chrome or Chromium browser. Run from this directory:

```sh
node build.js
node tests.js
node browser-smoke.js
node benchmarks.js
```

Set `CHROME_BIN` to the browser executable if it is outside the detected Linux or macOS locations. The browser suite checks the built artifact offline. If local-file navigation is restricted, it serves the file over loopback and disables networking after load. Set `AUDIT_SCREENSHOT_DIR` to save viewport captures. Use `node benchmarks.js --json` for machine-readable comparisons.

Edit `template.html` and `lab.js` for the interface and `engine.js` for the calculations. Rebuild to update the standalone file. Existing numerical tests also exercise compatibility code.

## Method and limits

The calculator models equal-length requests running together on one GPU. Published dense hardware ceilings bound arithmetic and transfer rates. Efficiencies, temporary buffers, operating power and prices are assumptions. Results represent mathematical estimates. Real kernels, queues, power consumption and memory allocation can differ. The twelve published inter-token observations illustrate this difference.

[Equations and assumptions](MATH_SPEC.md) · [Hardware, price and measurement sources](SOURCES.md) · [MIT license](LICENSE)
