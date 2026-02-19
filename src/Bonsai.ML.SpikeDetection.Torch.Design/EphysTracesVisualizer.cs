using Bonsai;
using Bonsai.Design;
using Hexa.NET.ImGui;
using Hexa.NET.ImPlot;
using System;
using System.Windows.Forms;
using System.Runtime.InteropServices;
using System.Collections.Generic;
using System.Numerics;
using System.Reactive;
using static TorchSharp.torch;
using TorchSharp;


namespace Bonsai.ML.SpikeDetection.Torch.Design;

public class EphysTracesVisualizer : BufferedVisualizer
{
    private ImGuiControl _control;
    private Tensor _data;
    private bool _pause = false;

    internal ImGuiControl Control => _control;

    internal event EventHandler PlotDataExtensions;

    internal void PauseUpdate()
    {
        _pause = !_pause;
    }

    unsafe private void PlotData()
    {
        if (_data is null) return;

        var nChannels = _data.size(0);
        var nSamples = (int)_data.size(1);

        if (!ImPlot.BeginPlot("##plot"u8, new Vector2(-1, -1)))
            return;

        try
        {
            ImPlot.SetupAxes(string.Empty, string.Empty);

            var color = new Vector4(0, 0, 0, 0.4f);
            ImPlot.PushStyleColor(ImPlotCol.Line, color);
            try
            {
                var strideBytes = (nint)(_data.stride(0) * _data.ElementSize);
                var basePtr = (byte*)THSTensor_data(_data.Handle);

                for (int i = 0; i < nChannels; i++)
                    ImPlot.PlotLine(string.Empty, (float*)(basePtr + strideBytes * i), nSamples);
            }
            finally
            {
                ImPlot.PopStyleColor();
            }

            try
            {
                PlotDataExtensions?.Invoke(this, EventArgs.Empty);
            }
            catch (Exception ex)
            {
                Console.WriteLine(ex);
            }
        }
        finally
        {
            ImPlot.EndPlot();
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

            if (ImGui.Begin(nameof(EphysTracesVisualizer)))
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
                ImGuiP.DockBuilderDockWindow(nameof(EphysTracesVisualizer), node.ID);
            }
        };

        var visualizerService = (IDialogTypeVisualizerService)provider.GetService(typeof(IDialogTypeVisualizerService));
        visualizerService?.AddControl(_control);
    }

    public override void Show(object value)
    {
        _control.Invalidate();

        if (value is not Tensor data || _pause)
            return;

        var nChannels = data.size(1);

        var newData = data
            .detach()
            .transpose(0, 1)
            .to(ScalarType.Float32)
            .cpu()
            .contiguous();

        var offsets = arange(0, nChannels, dtype: ScalarType.Float32).unsqueeze(1);

        _data = (newData + offsets).clone();
    }

    public new void ShowBuffer(IList<Timestamped<object>> values)
    {
        if (values.Count == 0) return;
        Show(values[values.Count - 1].Value);
    }

    public override void Unload()
    {
        _data?.Dispose();
        _data = null;
        PlotDataExtensions = null;
        _control.Dispose();
        _control = null;
        _pause = false;
    }

    [DllImport("LibTorchSharp")]
    static extern IntPtr THSTensor_data(IntPtr handle);

}
