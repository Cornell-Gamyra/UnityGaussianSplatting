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
    // URP integration for both multi-pass and single-pass XR.
    // The main camera keeps the MSAA level selected in URP, while the Gaussian
    // accumulation target remains single-sampled for substantially lower cost.
    // A resolved/copied camera depth texture is used so Gaussian rendering can
    // depth-test against normal scene geometry without matching the camera MSAA count.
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
            static readonly int s_customStereoEyeIndex = Shader.PropertyToID("_CustomStereoEyeIndex");

            class PassData
            {
                internal UniversalCameraData CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle ResolvedDepth;
                internal TextureHandle GaussianSplatRT;
                internal bool IsSinglePassStereo;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                bool isSinglePassStereo =
                    XRSettings.enabled &&
                    cameraData.camera.stereoEnabled &&
                    (XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.SinglePassInstanced ||
                     XRSettings.stereoRenderingMode == XRSettings.StereoRenderingMode.SinglePassMultiview) &&
                    cameraData.cameraTargetDescriptor.dimension == TextureDimension.Tex2DArray;

                RenderTextureDescriptor rtDesc = cameraData.cameraTargetDescriptor;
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
                passData.IsSinglePassStereo = isSinglePassStereo;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.cameraDepthTexture, AccessFlags.Read);
                builder.UseTexture(gaussianSplatRT, AccessFlags.Write);
                builder.AllowPassCulling(false);

                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_profilingSampler);

                    commandBuffer.SetGlobalTexture(s_gaussianSplatRT, data.GaussianSplatRT);

                    if (data.IsSinglePassStereo)
                    {
                        // Prepare expensive work once. This sorts once and calculates both
                        // eye view-data entries in one compute dispatch.
                        var renderData = GaussianSplatRenderSystem.instance.PrepareSplats(
                            data.CameraData.camera,
                            commandBuffer);

                        // Unity's XR array targets are rendered explicitly per slice here.
                        // Binding the matching resolved-depth slice preserves the v3 depth
                        // behavior that removed controller/geometry artifacts.
                        for (int eye = 0; eye < 2; eye++)
                        {
                            commandBuffer.SetRenderTarget(
                                data.GaussianSplatRT,
                                data.ResolvedDepth,
                                0,
                                CubemapFace.Unknown,
                                eye);

                            commandBuffer.ClearRenderTarget(false, true, Color.clear);
                            GaussianSplatRenderSystem.instance.RenderPreparedSplats(commandBuffer, eye);
                        }

                        Material matComposite = renderData.matComposite;
                        if (matComposite == null)
                            return;

                        commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);
                        matComposite.SetTexture(s_gaussianSplatRT, data.GaussianSplatRT);

                        // Composite each Gaussian array slice into the corresponding XR
                        // camera slice. Pass 1 of the composite shader is the Texture2DArray path.
                        for (int eye = 0; eye < 2; eye++)
                        {
                            commandBuffer.SetRenderTarget(
                                data.SourceTexture,
                                0,
                                CubemapFace.Unknown,
                                eye);

                            commandBuffer.SetGlobalInt(s_customStereoEyeIndex, eye);
                            commandBuffer.DrawProcedural(
                                Matrix4x4.identity,
                                matComposite,
                                1,
                                MeshTopology.Triangles,
                                3,
                                1);
                        }

                        commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                    }
                    else
                    {
                        // Existing v3 path: single-sample Gaussian accumulation + resolved depth.
                        CoreUtils.SetRenderTarget(
                            commandBuffer,
                            data.GaussianSplatRT,
                            data.ResolvedDepth,
                            ClearFlag.Color,
                            Color.clear);

                        Material matComposite = GaussianSplatRenderSystem.instance.SortAndRenderSplats(
                            data.CameraData.camera,
                            commandBuffer);

                        if (matComposite == null)
                            return;

                        commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);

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
