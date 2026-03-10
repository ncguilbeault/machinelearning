using Bonsai;
using Bonsai.Design;
using Hexa.NET.ImGui;
using Hexa.NET.ImPlot;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Reactive;
using System.Windows.Forms;
using System.Runtime.InteropServices;

using TorchSharp;
using static TorchSharp.torch;
using TorchSharp.Modules;

[assembly: TypeVisualizer(typeof(Bonsai.ML.SpikeDetection.Torch.Design.SignalPeaksOverlay),
    Target = typeof(MashupSource<Bonsai.ML.SpikeDetection.Torch.Design.ThresholdCrossingsVisualizer, Bonsai.ML.SpikeDetection.Torch.Design.SignalPeaksVisualizer>))]

namespace Bonsai.ML.SpikeDetection.Torch.Design;

public class SignalPeaksOverlay : DialogTypeVisualizer
{
    private List<Tensor> _xPos;
    private List<Tensor> _yPos;
    private int _nChannels;
    private bool _pause = false;

    internal void PauseUpdate()
    {
        _pause = !_pause;
    }

    internal int ColorIdx { get; set; } = 0;

    /// <inheritdoc/>
    public override void Show(object value)
    {
        if (_pause)
            return;

        var (rawDataObj, peaksObj) = (ValueTuple<object, object>)value;
        var rawData = (Tensor)rawDataObj;
        var peaks = (SignalPeaks)peaksObj;
        var indices = peaks.Indices;

        if (_xPos is null)
        {
            _xPos = new();
            _yPos = new();
        }
        else
        {
            _xPos.Clear();
            _yPos.Clear();
        }

        for (int i = 0; i < indices.Count; i++)
        {
            var xPos = indices[i]
                .detach()
                .cpu()
                .to(ScalarType.Float32)
                .contiguous()
                .clone();

            var yPos = rawData[TensorIndex.Colon, i]
                .index_select(0, indices[i])
                .detach()
                .cpu()
                .to(ScalarType.Float32)
                .contiguous()
                .clone();

            _xPos.Add(xPos);
            _yPos.Add(yPos + i);
        }

        _nChannels = indices.Count;
    }

    /// <inheritdoc/>
    unsafe public override void Load(IServiceProvider provider)
    {
        if (provider.GetService(typeof(MashupVisualizer)) is ThresholdCrossingsVisualizer visualizer)
        {
            visualizer.BaseVisualizer.PlotDataExtensions += (sender, args) =>
            {
                if (_xPos is null)
                    return;

                var color = ImPlot.GetColormapColor(ColorIdx);

                ImPlot.PushStyleColor(ImPlotCol.MarkerFill, color);
                var strideBytes = (int)(_xPos[0].stride(0) * _xPos[0].ElementSize);

                for (int i = 0; i < _nChannels; i++)
                {
                    ImPlot.PlotScatter(string.Empty, (float*)THSTensor_data(_xPos[i].Handle), (float*)THSTensor_data(_yPos[i].Handle), (int)_xPos[i].size(0), ImPlotScatterFlags.None, 0, strideBytes);
                }
                // ImPlot.PopStyleVar();
                ImPlot.PopStyleColor();
            };
        }
    }

    /// <inheritdoc/>
    public override void Unload()
    {
        _xPos?.Clear();
        _yPos?.Clear();
        _pause = false;
    }

    [DllImport("LibTorchSharp")]
    static extern IntPtr THSTensor_data(IntPtr handle);
}
