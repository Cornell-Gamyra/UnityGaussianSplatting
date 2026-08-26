// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Composite"
{
    SubShader
    {
        // Pass 0: original non-MSAA composite path.
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc
            #include "UnityCG.cginc"

            struct v2f
            {
                float4 vertex : SV_POSITION;
            };

            v2f vert (uint vtxID : SV_VertexID)
            {
                v2f o;
                float2 quadPos = float2(vtxID&1, (vtxID>>1)&1) * 4.0 - 1.0;
                o.vertex = float4(quadPos, 1, 1);
                return o;
            }

            Texture2D _GaussianSplatRT;

            half4 frag (v2f i) : SV_Target
            {
                half4 col = _GaussianSplatRT.Load(int3(i.vertex.xy, 0));
                if (col.a <= 0.0h)
                    return half4(0, 0, 0, 0);

                return float4(GammaToLinearSpace(col.rgb / col.a), col.a);
            }
            ENDCG
        }

        // Pass 1: MSAA-aware composite path.
        //
        // Do NOT resolve the Gaussian target before compositing. A pre-resolve mixes
        // Gaussian samples that passed depth testing with samples occupied by opaque
        // geometry, which creates dark/speckled edges on controllers and other meshes.
        // Reading SV_SampleIndex keeps Gaussian and camera samples aligned.
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha

            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vertMSAA
            #pragma fragment fragMSAA
            #pragma require compute
            #pragma use_dxc
            #include "UnityCG.cginc"

            struct v2fMSAA
            {
                float4 vertex : SV_POSITION;
            };

            v2fMSAA vertMSAA (uint vtxID : SV_VertexID)
            {
                v2fMSAA o;
                float2 quadPos = float2(vtxID&1, (vtxID>>1)&1) * 4.0 - 1.0;
                o.vertex = float4(quadPos, 1, 1);
                return o;
            }

            Texture2DMS<half4> _GaussianSplatRT;

            half4 fragMSAA (v2fMSAA i, uint sampleIndex : SV_SampleIndex) : SV_Target
            {
                half4 col = _GaussianSplatRT.Load(int2(i.vertex.xy), sampleIndex);
                if (col.a <= 0.0h)
                    return half4(0, 0, 0, 0);

                return float4(GammaToLinearSpace(col.rgb / col.a), col.a);
            }
            ENDCG
        }
    }
}
