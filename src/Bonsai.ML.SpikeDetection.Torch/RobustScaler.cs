using System;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.SpikeDetection.Torch;

public class RobustScaler : Module<Tensor, Tensor>
{
    private readonly int _numChannels;
    private Tensor _learningRateMedian0;
    private Tensor _learningRateMad0;
    private readonly double _scale;
    private readonly double _eps;
    private readonly bool _warmupInit;
    private readonly double? _decay;
    private readonly int _itersPerBatch;
    private readonly double _clampSMin;
    private Tensor _medians;
    private Tensor _mads;
    private Tensor _counts;
    private Tensor _quantile;
    private bool _initialized;

    public Tensor Medians => _medians;

    public RobustScaler(
        int numChannels,
        double lr_m = 0.05,
        double lr_s = 0.05,
        double scale = 1.4826,
        double eps = 1e-10,
        bool warmupInit = true,
        double? decay = null,
        int itersPerBatch = 2,
        Device device = null
    ) : base(nameof(RobustScaler))
    {
        _numChannels = numChannels;
        _learningRateMedian0 = tensor(lr_m);
        _learningRateMad0 = tensor(lr_s);
        _scale = scale;
        _eps = eps;
        _warmupInit = warmupInit;
        _decay = decay;
        _itersPerBatch = Math.Max(1, itersPerBatch);

        _medians = zeros([_numChannels], dtype: ScalarType.Float32);
        _mads = ones([_numChannels], dtype: ScalarType.Float32);
        _counts = zeros([], dtype: ScalarType.Int64);
        _initialized = false;
        _quantile = tensor(0.5);

        RegisterComponents();
        if (device != null && device.type != DeviceType.CPU)
        {
            this.to(device);
        }
    }

    private (Tensor learningRateMedian, Tensor learningRateMad) UpdateLearningRate()
    {
        if (_decay is null) return (_learningRateMedian0, _learningRateMad0);
        var tt = _counts + 1;
        var factor = tt.pow(_decay.Value);
        return (_learningRateMedian0 / factor, _learningRateMad0 / factor);
    }

    /// <summary>
    /// Update internal (m,s) from a streaming batch x shaped (..., C).
    /// </summary>
    public void Update(Tensor x)
    {
        using var ng = no_grad();

        if (x.dtype != _quantile.dtype)
            _quantile = _quantile.to(x.dtype);

        // Optional warm-start on first batch using exact batch median + batch MAD
        if (_warmupInit && !_initialized)
        {
            var median = quantile(x, _quantile, dim: 0);
            var mad = quantile((x - median).abs(), _quantile, dim: 0).clamp_min(_clampSMin);

            _medians.copy_(median.to(_medians.dtype).to(_medians.device));
            _mads.copy_(mad.to(_mads.dtype).to(_mads.device));

            _initialized = true;

            _counts.add_(1);
            return;
        }

        var (learningRateMedian, learningRateMad) = UpdateLearningRate();

        // var xb32 = xb.to_type(ScalarType.Float32);
        // var m32 = _medians.to_type(ScalarType.Float32);
        // var s32 = _mads.to_type(ScalarType.Float32);

        // A tiny fixed loop per batch (1–4) is cheap and improves accuracy
        for (int k = 0; k < _itersPerBatch; k++)
        {
            var residuals = x - _medians;
            var stepMedian = residuals.sign().mean([0]);
            _medians += (float)learningRateMedian * stepMedian;
            var deviation = (x - _medians).abs();
            var stepMad = (deviation - _mads).sign().mean([0]);
            _mads += (float)learningRateMad * stepMad;
            _mads = _mads.clamp_min(_eps);
        }

        if (!_initialized)
        {
            _initialized = true;
        }

        _counts.add_(1);
    }

    /// <summary>
    /// Transform using current state (does not update).
    /// </summary>
    public Tensor Transform(Tensor x)
    {
        return (x - _medians) / (_scale * _mads).clamp_min(_eps);
    }

    /// <summary>
    /// Update then transform (common in streaming).
    /// </summary>
    public Tensor UpdateTransform(Tensor x)
    {
        Update(x);
        return Transform(x);
    }

    public override Tensor forward(Tensor x)
    {
        // By default, forward is a pure transform.
        // For stateful streaming, call Update/UpdateTransform explicitly.
        return Transform(x);
    }
}
