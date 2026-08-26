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
    // URP integration that keeps the Gaussian accumulation target single-sampled,
    // while the camera itself can remain MSAA. A resolved/copied camera depth texture
    // is requested from URP so the single-sample Gaussian color target can depth-test
    // against a sample-compatible depth surface.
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
                internal TextureHandle ResolvedDepth;
                internal TextureHandle GaussianSplatRT;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                // Keep Gaussian accumulation single-sampled. The main camera/XR target
                // still uses the MSAA level selected in URP (for example 4x).
                RenderTextureDescriptor rtDesc = cameraData.cameraTargetDescriptor;
                rtDesc.depthBufferBits = 0;
                rtDesc.msaaSamples = 1;
                rtDesc.bindMS = false;
                rtDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;

                var textureHandle = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    rtDesc,
                    GaussianSplatRTName,
                    true);

                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.ResolvedDepth = resourceData.cameraDepthTexture;
                passData.GaussianSplatRT = textureHandle;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.cameraDepthTexture, AccessFlags.Read);
                builder.UseTexture(textureHandle, AccessFlags.Write);
                builder.AllowPassCulling(false);

                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_profilingSampler);

                    commandBuffer.SetGlobalTexture(s_gaussianSplatRT, data.GaussianSplatRT);

                    // Both attachments are single-sample here. The depth texture is the
                    // URP-provided resolved/copied depth requested by ConfigureInput(Depth).
                    CoreUtils.SetRenderTarget(
                        commandBuffer,
                        data.GaussianSplatRT,
                        data.ResolvedDepth,
                        ClearFlag.Color,
                        Color.clear);

                    Material matComposite = GaussianSplatRenderSystem.instance.SortAndRenderSplats(
                        data.CameraData.camera,
                        commandBuffer);

                    commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

                    Blitter.BlitCameraTexture(
                        commandBuffer,
                        data.GaussianSplatRT,
                        data.SourceTexture,
                        matComposite,
                        0);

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

            // Ask URP to make a camera depth texture available before this pass.
            // This is intentionally done here; Unity's URP API documents ConfigureInput
            // as an AddRenderPasses-time requirement.
            m_Pass.ConfigureInput(ScriptableRenderPassInput.Depth);
            renderer.EnqueuePass(m_Pass);
        }

        protected override void Dispose(bool disposing)
        {
            m_Pass = null;
        }
    }
}
#endif // #if GS_ENABLE_URP
