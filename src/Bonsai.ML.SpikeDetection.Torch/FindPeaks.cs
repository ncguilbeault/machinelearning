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
        return source.Select(x =>
        {
            using var d = NewDisposeScope();

            var numSamples = x.size(0);
            var numChannels = x.size(1);

            if (PeakMethod == Method.LocalMinima)
                x = -x;

            Tensor peakMask;
            List<Tensor> peakIndices = new();
            List<Tensor> waveforms = new();

            if (numSamples < 3)
            {
                peakMask = zeros_like(x, dtype: ScalarType.Bool).MoveToOuterDisposeScope();
                for (int ch = 0; ch < numChannels; ch++)
                {
                    waveforms.Add(empty([0, _windowSize], dtype: x.dtype, device: x.device).MoveToOuterDisposeScope());
                    peakIndices.Add(empty([0], dtype: ScalarType.Int64, device: x.device).MoveToOuterDisposeScope());
                }
                return new SignalPeaks(waveforms, peakMask, peakIndices);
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

            peakMask = (candidates & (x == pooled)).MoveToOuterDisposeScope();
            var countPeaks = peakMask.sum(dim: 0);

            for (int ch = 0; ch < numChannels; ch++)
            {
                var indices = nonzero(peakMask[TensorIndex.Colon, TensorIndex.Single(ch)]).squeeze(1).MoveToOuterDisposeScope();
                peakIndices.Add(indices);
                var numPeaks = countPeaks[ch].item<long>();
                var waveformsCh = empty([numPeaks, _windowSize], dtype: x.dtype, device: x.device);
                for (int i = 0; i < numPeaks; i++)
                {
                    var idx = indices[i].item<long>();
                    var start = Math.Max(0, idx - _windowSize / 2);
                    var end = Math.Min(numSamples, idx + _windowSize / 2);
                    var waveform = x[TensorIndex.Slice(start, end), TensorIndex.Single(ch)];
                    if (waveform.size(0) < _windowSize)
                    {
                        var paddedWaveform = zeros([_windowSize], dtype: x.dtype, device: x.device);
                        var startPad = (_windowSize - waveform.size(0)) / 2;
                        paddedWaveform.index_put_(TensorIndex.Slice(startPad, startPad + waveform.size(0)), waveform);
                        waveformsCh.index_put_(TensorIndex.Single(i), paddedWaveform);
                    }
                    else
                    {
                        waveformsCh.index_put_(TensorIndex.Single(i), waveform);
                    }
                }
                waveforms.Add(waveformsCh.MoveToOuterDisposeScope());
            }
            return new SignalPeaks(waveforms, peakMask, peakIndices);
        });
    }
}
