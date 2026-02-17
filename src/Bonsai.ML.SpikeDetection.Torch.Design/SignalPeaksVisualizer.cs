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

[assembly: TypeVisualizer(typeof(Bonsai.ML.SpikeDetection.Torch.Design.SignalPeaksVisualizer),
    Target = typeof(Bonsai.ML.SpikeDetection.Torch.SignalPeaks))]

namespace Bonsai.ML.SpikeDetection.Torch.Design;

public class SignalPeaksVisualizer : DialogTypeVisualizer
{
    public override void Load(IServiceProvider provider)
    {
    }

    public override void Show(object value)
    {
    }

    public override void Unload()
    {
    }
}
