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
    private int _windowSize = 1;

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

    public int WindowSize
    {
        get => _windowSize;
        set => _windowSize = Math.Max(1, value);
    }

    public Method PeakMethod { get; set; } = Method.LocalMinima;

    public enum Method
    {
        LocalMaxima,
        LocalMinima
    }

    public IObservable<SignalPeaks> Process(IObservable<Tensor> source)
    {
        return source.Select(value =>
        {
            using var d = NewDisposeScope();

            var numSamples = value.size(0);
            var numChannels = (int)value.size(1);
            var windowSize = _windowSize;
            var minHeight = _minHeight;
            var minDistance = _minDistance;
            var threshold = _threshold;

            var x = PeakMethod == Method.LocalMaxima ? value : -value;

            var type = x.dtype;
            var device = x.device;

            Tensor events = zeros_like(x, dtype: ScalarType.Int8);
            List<Tensor> peakIndices = new();
            List<Tensor> waveforms = new();

            if (numSamples < 3)
            {
                events = events.MoveToOuterDisposeScope();
                for (int ch = 0; ch < numChannels; ch++)
                {
                    waveforms.Add(empty([0, numChannels, windowSize], dtype: type, device: device).MoveToOuterDisposeScope());
                    peakIndices.Add(empty([0], dtype: ScalarType.Int64, device: device).MoveToOuterDisposeScope());
                }
                return new SignalPeaks(events, waveforms, peakIndices);
            }

            var xm1 = x.slice(0, 0, numSamples - 2, 1);
            var x0 = x.slice(0, 1, numSamples - 1, 1);
            var xp1 = x.slice(0, 2, numSamples, 1);

            var candidates = zeros_like(x, dtype: ScalarType.Bool);
            candidates[TensorIndex.Slice(1, -1)] = (x0 > xm1) & (x0 >= xp1);

            if (minHeight.HasValue)
                candidates &= x >= minHeight.Value;

            if (threshold.HasValue)
            {
                var left = empty_like(x);
                left[0] = float.NegativeInfinity;
                left[TensorIndex.Slice(1, null)] = x.slice(0, 0, numSamples - 1, 1);

                var right = empty_like(x);
                right[-1] = float.NegativeInfinity;
                right[TensorIndex.Slice(null, -1)] = x.slice(0, 1, numSamples, 1);

                var neighMax = maximum(left, right);
                candidates &= x - neighMax >= threshold.Value;
            }

            var xChFirst = x.transpose(0, 1).unsqueeze(0);
            var pooled = functional.max_pool1d(xChFirst, kernel_size: 2 * minDistance + 1, stride: 1, padding: minDistance).squeeze(0).transpose(0, 1);

            events.set_(candidates & (x == pooled));
            var countPeaks = events.sum(dim: 0);

            for (int ch = 0; ch < numChannels; ch++)
            {
                var indices = nonzero(events[TensorIndex.Colon, ch]).squeeze(1);
                peakIndices.Add(indices.MoveToOuterDisposeScope());
                var numPeaks = countPeaks[ch].item<long>();
                var waveformsCh = empty([numPeaks, numChannels, windowSize], dtype: type, device: device);
                for (int i = 0; i < numPeaks; i++)
                {
                    var idx = indices[i].item<long>();
                    var start = Math.Max(0, idx - windowSize / 2);
                    var end = Math.Min(numSamples, idx + windowSize / 2);
                    var waveform = value[TensorIndex.Slice(start, end)].T;
                    var waveformSize = end - start;
                    if (waveformSize < windowSize)
                    {
                        var paddedWaveform = zeros([numChannels, windowSize], dtype: type, device: device);
                        if (start == 0)
                            paddedWaveform.index_put_(waveform, TensorIndex.Colon, TensorIndex.Slice(windowSize - end, windowSize));
                        else
                            paddedWaveform.index_put_(waveform, TensorIndex.Colon, TensorIndex.Slice(0, waveformSize));
                        waveformsCh.index_put_(paddedWaveform, i);
                    }
                    else
                    {
                        waveformsCh.index_put_(waveform, i);
                    }
                }
                waveforms.Add(waveformsCh.MoveToOuterDisposeScope());
            }
            events = events.MoveToOuterDisposeScope();
            return new SignalPeaks(events, waveforms, peakIndices);
        });
    }
}
