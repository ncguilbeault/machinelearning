/*
import torch
import torch.nn.functional as F

def find_peaks_torch(
    x: torch.Tensor,            # [T, C]
    min_height: float | None = None,
    min_distance: int = 1,
    threshold: float | None = None,  # like a simple neighbor-difference threshold
    keep_plateaus: bool = False,
):
    """
    Returns:
      peak_mask: [T, C] bool
      peak_indices: list[Tensor] length C, each is 1D indices for that channel
    """
    assert x.ndim == 2, "x must be [T, C]"
    T, C = x.shape
    if T < 3:
        peak_mask = torch.zeros_like(x, dtype=torch.bool)
        return peak_mask, [torch.empty(0, dtype=torch.long, device=x.device) for _ in range(C)]

    # --- 1) local maxima candidates (strict-ish) ---
    xm1 = x[:-2]
    x0  = x[1:-1]
    xp1 = x[2:]

    if keep_plateaus:
        # plateau-aware candidate: rising edge then not lower than next, and not lower than prev
        # (this is a simplified plateau handling, not identical to SciPy’s plateau bookkeeping)
        cand_mid = (x0 >= xm1) & (x0 >= xp1) & ((x0 > xm1) | (x0 > xp1))
    else:
        cand_mid = (x0 > xm1) & (x0 >= xp1)

    cand = torch.zeros((T, C), dtype=torch.bool, device=x.device)
    cand[1:-1] = cand_mid

    # --- 2) height filter ---
    if min_height is not None:
        cand &= (x >= min_height)

    # --- 3) simple threshold vs neighbors (optional) ---
    # SciPy's 'threshold' is defined around neighbor differences; this is a common fast variant:
    if threshold is not None:
        # compare to immediate neighbors
        left  = torch.empty_like(x); left[0] = -torch.inf; left[1:] = x[:-1]
        right = torch.empty_like(x); right[-1] = -torch.inf; right[:-1] = x[1:]
        neigh_max = torch.maximum(left, right)
        cand &= (x - neigh_max >= threshold)

    # --- 4) min_distance via max-pool NMS ---
    # Use pooling over time, independently per channel.
    # Prepare shape for pool1d: [N, C_in, L] -> here N=1, C_in=C, L=T
    x_ch_first = x.transpose(0, 1).unsqueeze(0)          # [1, C, T]

    k = 2 * min_distance + 1
    # padding so output length is T
    pooled = F.max_pool1d(x_ch_first, kernel_size=k, stride=1, padding=min_distance)  # [1, C, T]
    pooled = pooled.squeeze(0).transpose(0, 1)           # [T, C]

    # Keep only points that are equal to the local max within the window
    # AND were local-max candidates.
    peak_mask = cand & (x == pooled)

    # Tie-handling note:
    # If there are flat equal-height maxima within the distance window, this keeps all of them.
    # If you want *one* per window, you can break ties by adding a tiny index-based epsilon.

    peak_indices = [torch.nonzero(peak_mask[:, ch], as_tuple=False).squeeze(1) for ch in range(C)]
    return peak_mask, peak_indices
*/
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.SpikeDetection.Torch;

[Combinator]
[Description("Detects peaks in the input signal based on local maxima or minima.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class FindPeaks
{
    private double? _minHeight;
    private int _minDistance;
    private double? _threshold;

    public double? MinHeight
    {
        get => _minHeight;
        set => _minHeight = value;
    }

    public int MinDistance
    {
        get => _minDistance;
        set => _minDistance = Math.Max(0, value);
    }

    public double? Threshold
    {
        get => _threshold;
        set => _threshold = value;
    }

    public Method PeakMethod { get; set; } = Method.LocalMinima;

    public enum Method
    {
        LocalMaxima,
        LocalMinima
    }

    public IObservable<SignalPeaks> Process(IObservable<Tensor> source)
    {
        return source.Select(x =>
        {
            var numSamples = x.size(0);
            var numChannels = x.size(1);

            if (PeakMethod == Method.LocalMinima)
                x = -x;

            Tensor peakMask;
            List<Tensor> peakIndices;

            if (numSamples < 3)
            {
                peakMask = zeros_like(x, dtype: ScalarType.Bool);
                peakIndices = new List<Tensor>();
                for (int ch = 0; ch < numChannels; ch++)
                    peakIndices.Add(empty([0], dtype: ScalarType.Int64, device: x.device));
                return new SignalPeaks(peakMask, peakIndices);
            }

            var xm1 = x.slice(0, 0, numSamples - 2, 1);
            var x0 = x.slice(0, 1, numSamples - 1, 1);
            var xp1 = x.slice(0, 2, numSamples, 1);

            var candidates = zeros_like(x, dtype: ScalarType.Bool);
            candidates[TensorIndex.Slice(1, -1)] = (x0 > xm1) & (x0 >= xp1);

            if (_minHeight.HasValue)
                candidates &= x >= _minHeight.Value;

            if (_threshold.HasValue)
            {
                var left = empty_like(x);
                left[0] = float.NegativeInfinity;
                left[TensorIndex.Slice(1, null)] = x.slice(0, 0, numSamples - 1, 1);

                var right = empty_like(x);
                right[-1] = float.NegativeInfinity;
                right[TensorIndex.Slice(null, -1)] = x.slice(0, 1, numSamples, 1);

                var neighMax = maximum(left, right);
                candidates &= x - neighMax >= _threshold.Value;
            }

            var xChFirst = x.transpose(0, 1).unsqueeze(0);
            var pooled = functional.max_pool1d(xChFirst, kernel_size: 2 * _minDistance + 1, stride: 1, padding: _minDistance).squeeze(0).transpose(0, 1);

            peakMask = candidates & (x == pooled);

            peakIndices = new List<Tensor>();
            for (int ch = 0; ch < numChannels; ch++)
            {
                var indices = nonzero(peakMask[TensorIndex.Colon, TensorIndex.Single(ch)]).squeeze(1);
                peakIndices.Add(indices);
            }
            return new SignalPeaks(peakMask, peakIndices);
        });
    }
}
