using System;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Xml.Serialization;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch;

[Combinator]
[Description("Applies an approximate MAD scaling transformation to the input tensor using a robust online estimation of the median and MAD.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class ScaleByMadRobustScaler
{
    private RobustScaler _scaler;
    public double LearningRateMedian { get; set; } = 0.05;
    public double LearningRateMad { get; set; } = 0.05;
    public double? LearningRateDecay { get; set; } = null;
    public int IterationsPerBatch { get; set; } = 1;
    public double ConvergenceThreshold { get; set; } = 1e-3;
    public string Path { get; set; } = "scaler_state.bin";
    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Select(x =>
        {
            _scaler ??= new RobustScaler(
                numChannels: (int)x.size(1),
                lr_m: LearningRateMedian,
                lr_s: LearningRateMad,
                decay: LearningRateDecay,
                itersPerBatch: IterationsPerBatch,
                convergenceThreshold: ConvergenceThreshold,
                device: x.device
            );

            if (!string.IsNullOrEmpty(Path) && System.IO.File.Exists(Path))
            {
                Console.WriteLine($"Found existing scaler state at {Path}. Attempting to load.");
                try
                {
                    _scaler.load(Path);
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Failed to load scaler state from {Path}: {ex.Message}. Starting with a new scaler.");
                }
            }

            if (_scaler.Converged)
                return _scaler.Transform(x);

            var scaled = _scaler.UpdateTransform(x);
            return scaled;

        }).Finally(() =>
        {
            Console.WriteLine("Processing completed. Disposing scaler and saving state if applicable.");

            if (!string.IsNullOrEmpty(Path))
            {
                try
                {
                    _scaler?.save(Path);
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Failed to save scaler state to {Path}: {ex.Message}. Changes may be lost.");
                }
            }

            _scaler?.Dispose();
            _scaler = null;
        });
    }
}
