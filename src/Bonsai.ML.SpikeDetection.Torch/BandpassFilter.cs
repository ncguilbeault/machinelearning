using System;
using System.ComponentModel;
using System.Linq;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that applies a bandpass filter to the input signal.
/// </summary>
[Combinator]
[Description("Applies a bandpass filter to the input signal.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class BandpassFilter
{
    private double _lowCutoff = 300.0;
    private double _highCutoff = 6000.0;
    private double _sampleRate = 30000.0;
    private int _order = 3;
    private int _axis = 1;
    private int? _padding = null;
    private int _padLength = 0;

    /// <summary>
    /// Gets or sets the low cutoff frequency of the bandpass filter in Hz.
    /// </summary>
    [Description("The low cutoff frequency of the bandpass filter in Hz.")]
    public double LowCutoff
    {
        get => _lowCutoff;
        set
        {
            if (value <= 0.0)
                throw new ArgumentOutOfRangeException(nameof(LowCutoff), "Low cutoff frequency must be positive.");
            _lowCutoff = value;
        }
    }

    /// <summary>
    /// Gets or sets the high cutoff frequency of the bandpass filter in Hz.
    /// </summary>
    [Description("The high cutoff frequency of the bandpass filter in Hz.")]
    public double HighCutoff
    {
        get => _highCutoff;
        set
        {
            if (value <= 0.0)
                throw new ArgumentOutOfRangeException(nameof(HighCutoff), "High cutoff frequency must be positive.");
            _highCutoff = value;
        }
    }

    /// <summary>
    /// Gets or sets the sample rate of the input signal in Hz.
    /// </summary>
    [Description("The sample rate of the input signal in Hz.")]
    public double SampleRate
    {
        get => _sampleRate;
        set
        {
            if (value <= 0.0)
                throw new ArgumentOutOfRangeException(nameof(SampleRate), "Sample rate must be positive.");
            _sampleRate = value;
        }
    }

    /// <summary>
    /// Gets or sets the order of the Butterworth filter.
    /// </summary>
    [Description("The order of the Butterworth filter.")]
    public int Order
    {
        get => _order;
        set
        {
            if (value <= 0)
                throw new ArgumentOutOfRangeException(nameof(Order), "Filter order must be positive.");
            _order = value;
        }
    }

    /// <summary>
    /// Gets or sets the axis along which to apply the bandpass filter. The default value is 1, which corresponds to the second dimension of the input tensor.
    /// </summary>
    [Description("The axis along which to apply the bandpass filter.")]
    public int Axis
    {
        get => _axis;
        set => _axis = value;
    }

    /// <summary>
    /// Gets or sets the number of samples to use for padding the input signal before applying the bandpass filter.
    /// </summary>
    [Description("The number of samples to use for padding the input signal before applying the bandpass filter.")]
    public int? Padding
    {
        get => _padding;
        set
        {
            if (value.HasValue)
            {
                if (value.Value < 0)
                    throw new ArgumentOutOfRangeException(nameof(Padding), "Padding must be non-negative.");

                _padLength = value.Value;
            }
            else
                _padLength = 3 * 2 * _order;

            _padding = value;
        }
    }

    /// <summary>
    /// Applies the bandpass filter to the input signal.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Select(value =>
        {
            using var d = NewDisposeScope();

            var axis = _axis;
            var padLength = _padLength;
            var sampleRate = _sampleRate;
            var lowCutoff = _lowCutoff;
            var highCutoff = _highCutoff;

            Tensor x = value;

            if (axis != -1)
                x = x.moveaxis([axis], [-1]);

            var leftPadded = flip(x[TensorIndex.Ellipsis, TensorIndex.Slice(1, padLength + 1)], dims: [-1]);
            var rightPadded = flip(x[TensorIndex.Ellipsis, TensorIndex.Slice(-padLength - 1, -1)], dims: [-1]);
            var xPadded = cat([leftPadded, x, rightPadded], dim: -1);

            var freqs = fft.rfftfreq(xPadded.size(-1), d: 1.0 / sampleRate).to(xPadded);

            var lowpass = 1.0 / sqrt(1.0 + (freqs / highCutoff).pow(2 * _order));
            var highpass = 1.0 / sqrt(1.0 + (lowCutoff / freqs.clamp_min(1e-30)).pow(2 * _order));
            var bandpass = (lowpass * highpass).pow(2);

            var filtered = fft.irfft(fft.rfft(xPadded) * bandpass);
            filtered = filtered[TensorIndex.Ellipsis, TensorIndex.Slice(padLength, -padLength)];

            if (axis != -1)
                filtered = filtered.moveaxis([-1], [axis]);

            return filtered.MoveToOuterDisposeScope();
        });
    }
}
