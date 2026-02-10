using System;
using System.Reactive;
using System.Reactive.Linq;
using System.ComponentModel;
using Bonsai.ML.Torch;
using TorchSharp;
using static TorchSharp.torch;
using System.Xml.Serialization;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that creates a probe geometry from the specified coordinates.
/// </summary>
[Combinator]
[Description("Creates a probe geometry from the specified coordinates.")]
[WorkflowElementCategory(ElementCategory.Source)]
[TypeConverter(typeof(TensorOperatorConverter))]
public class CreateProbeGeometry : IScalarTypeProvider
{
    private Tensor _coordinates = arange(0, 384, dtype: ScalarType.Float32);

    /// <inheritdoc/>
    public ScalarType Type { get; set; } = ScalarType.Float32;

    /// <summary>
    /// Gets or sets the coordinates of each recording site in the probe geometry.
    /// </summary>
    [Description("The coordinates of each recording site in the probe geometry.")]
    [TypeConverter(typeof(TensorConverter))]
    [XmlIgnore]
    public Tensor Coordinates
    {
        get => _coordinates;
        set => _coordinates = value;
    }

    /// <summary>
    /// Gets or sets the coordinates of each recording site in the probe geometry in XML string format.
    /// </summary>
    [Browsable(false)]
    [XmlElement(nameof(Coordinates))]
    [EditorBrowsable(EditorBrowsableState.Never)]
    public string CoordinatesXml
    {
        get => TensorConverter.ConvertToString(Coordinates, Type);
        set => Coordinates = TensorConverter.ConvertFromString(value, Type);
    }

    /// <summary>
    /// Generates a sequence containing a single probe geometry.
    /// </summary>
    /// <returns></returns>
    public IObservable<ProbeGeometry> Process()
    {
        return Observable.Return(new ProbeGeometry(_coordinates));
    }

    /// <summary>
    /// Generates a sequence containing a single probe geometry for each element in the input sequence.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<ProbeGeometry> Process<T>(IObservable<T> source)
    {
        return source.Select(_ => new ProbeGeometry(_coordinates));
    }
}
