using Bonsai.Expressions;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Linq;
using System.Linq.Expressions;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch.Design;

[TypeVisualizer(typeof(ThresholdCrossingsVisualizer))]
[WorkflowElementCategory(ElementCategory.Sink)]
[Description("")]
public class ThresholdCrossingsVisualizerBuilder : SingleArgumentExpressionBuilder
{
    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var parameterType = source.Type.GetGenericArguments()[0];
        if (parameterType != typeof(Tensor))
            throw new InvalidOperationException($"The input type must be {typeof(Tensor)}.");

        return Expression.Call(typeof(ThresholdCrossingsVisualizerBuilder), nameof(Process), null, source);
    }

    static IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source;
    }
}
