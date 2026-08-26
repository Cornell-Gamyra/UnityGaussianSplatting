// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Composite"
{
    SubShader
    {
        // Pass 0: normal Texture2D path (Multi Pass / non-XR).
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

        // Pass 1: Single Pass Instanced / Multiview Texture2DArray path.
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment fragArray
            #pragma require compute
            #pragma require 2darray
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

            Texture2DArray _GaussianSplatRT;
            int _CustomStereoEyeIndex;

            half4 fragArray (v2f i) : SV_Target
            {
                half4 col = _GaussianSplatRT.Load(
                    int4((int2)i.vertex.xy, _CustomStereoEyeIndex, 0));

                if (col.a <= 0.0h)
                    return half4(0, 0, 0, 0);

                return float4(GammaToLinearSpace(col.rgb / col.a), col.a);
            }
            ENDCG
        }
    }
}
