// SPDX-License-Identifier: MIT
#if GS_ENABLE_URP
#if !UNITY_6000_0_OR_NEWER
#error Unity Gaussian Splatting URP support only works in Unity 6 or later
#endif

using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.Rendering.RenderGraphModule;

namespace GaussianSplatting.Runtime
{
    // MSAA-compatible URP integration for the Sana runtime fork.
    // The Gaussian intermediate target mirrors the camera MSAA sample count so it can
    // share the camera depth buffer safely. The composite shader uses a per-sample
    // MSAA pass so opaque geometry edges are preserved instead of being contaminated
    // by a pre-resolved Gaussian image.
    //
    // ReSharper disable once InconsistentNaming
    class GaussianSplatURPFeature : ScriptableRendererFeature
    {
        class GSRenderPass : ScriptableRenderPass
        {
            const string GaussianSplatRTName = "_GaussianSplatRT";
            const string ProfilerTag = "GaussianSplatRenderGraph";
            static readonly ProfilingSampler s_profilingSampler = new(ProfilerTag);
            static readonly int s_gaussianSplatRT = Shader.PropertyToID(GaussianSplatRTName);

            class PassData
            {
                internal UniversalCameraData CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle SourceDepth;
                internal TextureHandle GaussianSplatRT;
                internal int MsaaSamples;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                RenderTextureDescriptor rtDesc = cameraData.cameraTargetDescriptor;
                rtDesc.depthBufferBits = 0;

                // IMPORTANT: keep the Gaussian color target sample-compatible with the
                // camera depth target. The original renderer forced this to 1, which is
                // incompatible with an MSAA depth attachment and causes artifacts around
                // regular Unity geometry when camera MSAA is enabled.
                int msaaSamples = Mathf.Max(1, cameraData.cameraTargetDescriptor.msaaSamples);
                rtDesc.msaaSamples = msaaSamples;

                // Keep the multisampled surface available to the composite shader instead
                // of allowing Unity to auto-resolve it. The MSAA composite pass reads the
                // matching sample with SV_SampleIndex.
                rtDesc.bindMS = msaaSamples > 1;
                rtDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;

                var textureHandle = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    rtDesc,
                    GaussianSplatRTName,
                    true);

                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.SourceDepth = resourceData.activeDepthTexture;
                passData.GaussianSplatRT = textureHandle;
                passData.MsaaSamples = msaaSamples;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.activeDepthTexture);
                builder.UseTexture(textureHandle, AccessFlags.Write);
                builder.AllowPassCulling(false);

                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_profilingSampler);

                    commandBuffer.SetGlobalTexture(s_gaussianSplatRT, data.GaussianSplatRT);

                    // Gaussian target and camera depth now have matching sample counts.
                    CoreUtils.SetRenderTarget(
                        commandBuffer,
                        data.GaussianSplatRT,
                        data.SourceDepth,
                        ClearFlag.Color,
                        Color.clear);

                    Material matComposite = GaussianSplatRenderSystem.instance.SortAndRenderSplats(
                        data.CameraData.camera,
                        commandBuffer);

                    commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

                    // Pass 0 = original non-MSAA path.
                    // Pass 1 = per-sample MSAA path. It reads the corresponding sample from
                    // _GaussianSplatRT and blends it into the corresponding camera sample.
                    int compositePass = data.MsaaSamples > 1 ? 1 : 0;
                    Blitter.BlitCameraTexture(
                        commandBuffer,
                        data.GaussianSplatRT,
                        data.SourceTexture,
                        matComposite,
                        compositePass);

                    commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                });
            }
        }

        GSRenderPass m_Pass;
        bool m_HasCamera;

        public override void Create()
        {
            m_Pass = new GSRenderPass
            {
                renderPassEvent = RenderPassEvent.BeforeRenderingTransparents
            };
        }

        public override void OnCameraPreCull(ScriptableRenderer renderer, in CameraData cameraData)
        {
            m_HasCamera = false;
            var system = GaussianSplatRenderSystem.instance;
            if (!system.GatherSplatsForCamera(cameraData.camera))
                return;

            m_HasCamera = true;
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            if (!m_HasCamera)
                return;
            renderer.EnqueuePass(m_Pass);
        }

        protected override void Dispose(bool disposing)
        {
            m_Pass = null;
        }
    }
}
#endif // #if GS_ENABLE_URP
