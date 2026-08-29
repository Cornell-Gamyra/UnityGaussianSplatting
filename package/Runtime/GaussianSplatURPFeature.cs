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
using UnityEngine.XR;

namespace GaussianSplatting.Runtime
{
    // Hybrid URP integration:
    //
    // Multi Pass / mono:
    //   Preserves the known-good v3 resolved-depth path.
    //
    // Single Pass Instanced / Multiview player builds:
    //   Uses a 2-slice, single-sample Gaussian accumulation target.
    //   Splat preparation/sorting is shared, while left/right eye data is
    //   projected separately and drawn into the corresponding array slice.
    //
    // The main XR camera target keeps the MSAA level configured in URP
    // (for example 4x). The Gaussian accumulation target stays 1x.
    //
    // ReSharper disable once InconsistentNaming
    class GaussianSplatURPFeature : ScriptableRendererFeature
    {
        class GSRenderPass : ScriptableRenderPass
        {
            const string GaussianSplatRTName = "_GaussianSplatRT";
            const string ProfilerTag = "GaussianSplatRenderGraph";

            static readonly ProfilingSampler s_ProfilingSampler = new(ProfilerTag);
            static readonly int s_GaussianSplatRT = Shader.PropertyToID(GaussianSplatRTName);
            static readonly int s_CustomStereoEyeIndex = Shader.PropertyToID("_CustomStereoEyeIndex");

            class PassData
            {
                internal UniversalCameraData CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle ResolvedDepth;
                internal TextureHandle GaussianSplatRT;
                internal bool IsStereo;
                internal bool SkipStereoInEditor;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();
                RenderTextureDescriptor cameraDescriptor = cameraData.cameraTargetDescriptor;

                bool singlePassRequested =
                    XRSettings.enabled &&
                    cameraData.camera.stereoEnabled &&
                    (XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.SinglePassInstanced ||
                     XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.SinglePassMultiview) &&
                    cameraDescriptor.dimension == TextureDimension.Tex2DArray &&
                    cameraDescriptor.volumeDepth >= 2;

                // The upstream Quest stereo work found Editor XR stereo detection
                // unreliable for this manual procedural path. Single Pass should be
                // evaluated in a Windows player build, not the Editor Game view.
                bool isStereo = singlePassRequested && !Application.isEditor;

                RenderTextureDescriptor rtDesc = cameraDescriptor;
                rtDesc.depthBufferBits = 0;
                rtDesc.msaaSamples = 1;
                rtDesc.bindMS = false;
                rtDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;

                var gaussianSplatRT = UniversalRenderer.CreateRenderGraphTexture(
                    renderGraph,
                    rtDesc,
                    GaussianSplatRTName,
                    true);

                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.ResolvedDepth = resourceData.cameraDepthTexture;
                passData.GaussianSplatRT = gaussianSplatRT;
                passData.IsStereo = isStereo;
                passData.SkipStereoInEditor = singlePassRequested && Application.isEditor;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.cameraDepthTexture, AccessFlags.Read);
                builder.UseTexture(gaussianSplatRT, AccessFlags.ReadWrite);
                builder.AllowPassCulling(false);

                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    // Avoid the known Editor-only stereo-array problem. Keep Multi Pass
                    // for normal Editor regression testing; use a Windows build for SPI.
                    if (data.SkipStereoInEditor)
                        return;

                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_ProfilingSampler);

                    commandBuffer.SetGlobalTexture(s_GaussianSplatRT, data.GaussianSplatRT);

                    if (data.IsStereo)
                    {
                        GaussianSplatRenderSystem.PreparedRenderData prepared =
                            GaussianSplatRenderSystem.instance.PrepareSplats(
                                data.CameraData.camera,
                                commandBuffer);

                        if (prepared == null || prepared.matComposite == null)
                            return;

                        // Render each eye into the matching slice of the 1x Gaussian
                        // color array while depth-testing against the matching slice of
                        // URP's resolved/copied camera depth texture.
                        for (int eye = 0; eye < 2; eye++)
                        {
                            CoreUtils.SetRenderTarget(
                                commandBuffer,
                                data.GaussianSplatRT,
                                data.ResolvedDepth,
                                ClearFlag.Color,
                                Color.clear,
                                0,
                                CubemapFace.Unknown,
                                eye);

                            GaussianSplatRenderSystem.instance.RenderPreparedSplats(
                                commandBuffer,
                                eye);
                        }

                        // Composite the Aras accumulation into the corresponding eye
                        // slice of the final XR camera target. The camera target itself
                        // retains URP's configured MSAA (for example 4x).
                        commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

                        for (int eye = 0; eye < 2; eye++)
                        {
                            CoreUtils.SetRenderTarget(
                                commandBuffer,
                                data.SourceTexture,
                                ClearFlag.None,
                                Color.clear,
                                0,
                                CubemapFace.Unknown,
                                eye);

                            commandBuffer.SetGlobalInt(s_CustomStereoEyeIndex, eye);

                            // Composite shader pass 1 is the Texture2DArray path.
                            commandBuffer.DrawProcedural(
                                Matrix4x4.identity,
                                prepared.matComposite,
                                1,
                                MeshTopology.Triangles,
                                3,
                                1);
                        }

                        commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                    }
                    else
                    {
                        // Known-good v3 path.
                        CoreUtils.SetRenderTarget(
                            commandBuffer,
                            data.GaussianSplatRT,
                            data.ResolvedDepth,
                            ClearFlag.Color,
                            Color.clear);

                        Material matComposite =
                            GaussianSplatRenderSystem.instance.SortAndRenderSplats(
                                data.CameraData.camera,
                                commandBuffer);

                        if (matComposite == null)
                            return;

                        commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

                        // Composite shader pass 0 is the original Texture2D path.
                        Blitter.BlitCameraTexture(
                            commandBuffer,
                            data.GaussianSplatRT,
                            data.SourceTexture,
                            matComposite,
                            0);

                        commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                    }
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

            // Required for the single-sample depth surface used by the v3
            // Gaussian target and by each Single Pass eye slice.
            m_Pass.ConfigureInput(ScriptableRenderPassInput.Depth);
            renderer.EnqueuePass(m_Pass);
        }

        protected override void Dispose(bool disposing)
        {
            m_Pass = null;
        }
    }
}
#endif // GS_ENABLE_URP
