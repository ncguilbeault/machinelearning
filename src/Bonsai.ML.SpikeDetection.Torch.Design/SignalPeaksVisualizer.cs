using Bonsai;
using Bonsai.Design;
using Hexa.NET.ImGui;
using Hexa.NET.ImPlot;
using Hexa.NET.Utilities.Text;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Reactive;
using System.Windows.Forms;
using System.Runtime.InteropServices;

using TorchSharp;
using static TorchSharp.torch;

[assembly: TypeVisualizer(typeof(Bonsai.ML.SpikeDetection.Torch.Design.SignalPeaksVisualizer),
    Target = typeof(Bonsai.ML.SpikeDetection.Torch.SignalPeaks))]

namespace Bonsai.ML.SpikeDetection.Torch.Design;

public class SignalPeaksVisualizer : DialogTypeVisualizer
{
    private ImGuiControl _control;
    private int _numChannels;
    private int _windowSize;
    private int _numWaveformChannels;
    private readonly List<Tensor> _waveforms = new();
    private readonly int _nWaveforms = 20;
    private int[] _currentHeads;
    private int[] _validWaveforms;

    internal ImGuiControl Control => _control;

    unsafe private void PlotData()
    {
        if (_waveforms.Count == 0)
            return;

        var numChannels = _numChannels;
        var windowSize = _windowSize;

        if (!ImGui.BeginTable("##table"u8, columns: 5, flags: ImGuiTableFlags.NoSavedSettings | ImGuiTableFlags.ScrollY, new Vector2(-1, -1)))
            return;

        try
        {
            for (int ch = 0; ch < numChannels; ch++)
            {
                var labelBuffer = stackalloc byte[32];
                var channelLabel = new StrBuilder(labelBuffer, 32);
                channelLabel.Reset();
                channelLabel.Append("CH"u8);
                channelLabel.Append(ch);
                channelLabel.End();

                if (ch % 5 == 0)
                    ImGui.TableNextRow();

                ImGui.TableNextColumn();

                if (!ImPlot.BeginPlot(channelLabel, new Vector2(-1, 100), flags: ImPlotFlags.NoFrame | ImPlotFlags.NoLegend | ImPlotFlags.NoMouseText | ImPlotFlags.NoInputs | ImPlotFlags.NoMenus))
                {
                    ImGui.Dummy(new Vector2(-1, 100));
                    continue;
                }

                try
                {
                    ImPlot.SetupAxes(string.Empty, string.Empty, ImPlotAxisFlags.NoDecorations | ImPlotAxisFlags.NoInitialFit | ImPlotAxisFlags.NoSideSwitch | ImPlotAxisFlags.NoGridLines | ImPlotAxisFlags.NoTickMarks | ImPlotAxisFlags.NoTickLabels);

                    ImPlot.SetupAxisLimits(ImAxis.X1, 0, windowSize, cond: ImPlotCond.Always);
                    ImPlot.SetupAxisLimits(ImAxis.Y1, -1.2f, 1.2f, cond: ImPlotCond.Always);

                    var color = ImPlot.GetColormapColor(ch);
                    color.W = 0.6f;
                    ImPlot.PushStyleColor(ImPlotCol.Line, color);
                    try
                    {
                        var strideBytes = (nint)(_waveforms[ch].stride(0) * _waveforms[ch].ElementSize);
                        var basePtr = (byte*)THSTensor_data(_waveforms[ch].Handle);

                        for (int i = 0; i < _validWaveforms[ch]; i++)
                            ImPlot.PlotLine(string.Empty, (float*)(basePtr + strideBytes * i), windowSize);
                    }
                    finally
                    {
                        ImPlot.PopStyleColor();
                    }
                }
                finally
                {
                    ImPlot.EndPlot();
                }
            }
        }
        finally
        {
            ImGui.EndTable();
        }
    }

    public override void Load(IServiceProvider provider)
    {
        _control = new ImGuiControl()
        {
            Dock = DockStyle.Fill
        };

        _control.Render += (sender, e) =>
        {
            var dockspaceId = ImGui.DockSpaceOverViewport(
                dockspaceId: 0,
                ImGui.GetMainViewport(),
                ImGuiDockNodeFlags.AutoHideTabBar | ImGuiDockNodeFlags.NoUndocking
            );

            ImGui.StyleColorsLight();
            ImPlot.StyleColorsLight(ImPlot.GetStyle());

            if (ImGui.Begin(nameof(SignalPeaksVisualizer)))
            {
                ImGui.BeginChild("##data"u8);
                PlotData();
                ImGui.EndChild();
            }

            ImGui.End();

            if (!ImGui.IsWindowDocked() &&
                ImGuiP.DockBuilderGetCentralNode(dockspaceId) is ImGuiDockNodePtr node &&
                !node.IsNull)
            {
                ImGuiP.DockBuilderDockWindow(nameof(SignalPeaksVisualizer), node.ID);
            }
        };

        var visualizerService = (IDialogTypeVisualizerService)provider.GetService(typeof(IDialogTypeVisualizerService));
        visualizerService?.AddControl(_control);
    }

    public override void Show(object value)
    {
        _control.Invalidate();

        if (value is not SignalPeaks data)
            return;

        if (data.Count == 0)
            return;

        var windowSize = data.WindowSize;
        var numChannels = data.NumChannels;
        var numWaveformChannels = data.NumWaveformChannels;

        if (windowSize != _windowSize || numChannels != _numChannels || numWaveformChannels != _numWaveformChannels)
        {
            _numChannels = numChannels;
            _numWaveformChannels = numWaveformChannels;
            _windowSize = windowSize;
            _currentHeads = new int[numChannels];
            _validWaveforms = new int[numChannels];
            for (int i = 0; i < numChannels; i++)
            {
                _waveforms.Add(empty([_nWaveforms, windowSize], dtype: ScalarType.Float32));
            }
        }

        for (int i = 0; i < numChannels; i++)
        {
            var currentHead = _currentHeads[i];
            var validWaveforms = _validWaveforms[i];

            var allWaveforms = data.Waveforms[i]
                .detach()
                .to(ScalarType.Float32)
                .cpu()
                .contiguous();

            var waveforms = allWaveforms[TensorIndex.Colon, i];

            waveforms /= waveforms.abs().max(dim: 1).values.unsqueeze(1) + 1e-10;

            var numWaveforms = (int)waveforms.size(0);

            if (numWaveforms == 0)
                continue;

            if (numWaveforms > _nWaveforms)
            {
                var waveformsToAdd = waveforms[TensorIndex.Slice(numWaveforms - _nWaveforms, numWaveforms)];
                var waveformIndices = arange(_nWaveforms);
                _waveforms[i].index_copy_(0, waveformIndices, waveformsToAdd);
                currentHead = 0;
                validWaveforms = _nWaveforms;
            }
            else if (currentHead + numWaveforms > _nWaveforms)
            {
                var numToEnd = _nWaveforms - currentHead;
                var waveformsToAddToEnd = waveforms[TensorIndex.Slice(0, numToEnd)];
                var waveformIndicesToEnd = arange(currentHead, _nWaveforms);
                _waveforms[i].index_copy_(0, waveformIndicesToEnd, waveformsToAddToEnd);

                currentHead = numWaveforms - numToEnd;
                var waveformsToAddToStart = waveforms[TensorIndex.Slice(numToEnd)];
                var waveformIndicesToStart = arange(0, currentHead);
                _waveforms[i].index_copy_(0, waveformIndicesToStart, waveformsToAddToStart);
                validWaveforms = _nWaveforms;
            }
            else
            {
                var waveformIndices = arange(currentHead, currentHead + numWaveforms);
                _waveforms[i].index_copy_(0, waveformIndices, waveforms);
                currentHead += numWaveforms;
                validWaveforms = Math.Max(validWaveforms, currentHead);
            }
            _currentHeads[i] = currentHead;
            _validWaveforms[i] = validWaveforms;
        }
    }

    public override void Unload()
    {
        _waveforms.Clear();
        _control?.Dispose();
        _control = null;
        _numChannels = 0;
        _windowSize = 0;
        _currentHeads = null;
        _validWaveforms = null;
    }

    [DllImport("LibTorchSharp")]
    static extern IntPtr THSTensor_data(IntPtr handle);
}
