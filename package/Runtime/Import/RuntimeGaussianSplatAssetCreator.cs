using System;
using System.IO;
using GaussianSplatting.Runtime.Import;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;

namespace GaussianSplatting.Runtime
{
    /// <summary>
    /// Build-safe runtime creator for GaussianSplatAsset.
    /// This avoids AssetDatabase/TextAsset import by storing packed bytes directly on the asset.
    /// First-pass format is intentionally lossless/simple: Float32 position, Float32 scale, Float32 color, Float32 SH, no chunks.
    /// </summary>
    public static class RuntimeGaussianSplatAssetCreator
    {
        public static GaussianSplatAsset CreateFromFile(string filePath)
        {
            if (string.IsNullOrWhiteSpace(filePath))
                throw new ArgumentException("Splat file path is empty.", nameof(filePath));

            if (!File.Exists(filePath))
                throw new FileNotFoundException("Splat file was not found.", filePath);

            NativeArray<InputSplatData> inputSplats = default;

            try
            {
                GaussianFileReader.ReadFile(filePath, out inputSplats);

                if (!inputSplats.IsCreated || inputSplats.Length == 0)
                    throw new Exception("No splats were read from file: " + filePath);

                if (inputSplats.Length > GaussianSplatAsset.kMaxSplats)
                    throw new Exception($"Splat count {inputSplats.Length} exceeds max supported count {GaussianSplatAsset.kMaxSplats}.");

                float3 boundsMin = new float3(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
                float3 boundsMax = new float3(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);

                for (int i = 0; i < inputSplats.Length; i++)
                {
                    Vector3 p = inputSplats[i].pos;
                    float3 fp = new float3(p.x, p.y, p.z);
                    boundsMin = math.min(boundsMin, fp);
                    boundsMax = math.max(boundsMax, fp);
                }

                GaussianSplatAsset.VectorFormat posFormat = GaussianSplatAsset.VectorFormat.Float32;
                GaussianSplatAsset.VectorFormat scaleFormat = GaussianSplatAsset.VectorFormat.Float32;
                GaussianSplatAsset.ColorFormat colorFormat = GaussianSplatAsset.ColorFormat.Float32x4;
                GaussianSplatAsset.SHFormat shFormat = GaussianSplatAsset.SHFormat.Float32;

                GaussianSplatAsset asset = ScriptableObject.CreateInstance<GaussianSplatAsset>();
                asset.name = Path.GetFileNameWithoutExtension(filePath);
                asset.Initialize(inputSplats.Length, posFormat, scaleFormat, colorFormat, shFormat, boundsMin, boundsMax, null);
                asset.SetDataHash(new Hash128((uint)inputSplats.Length, GaussianSplatAsset.kCurrentVersion, (uint)filePath.GetHashCode(), (uint)DateTime.UtcNow.Ticks));

                byte[] posData = CreatePositionBytes(inputSplats);
                byte[] otherData = CreateOtherBytes(inputSplats);
                byte[] colorData = CreateColorBytes(inputSplats);
                byte[] shData = CreateSHBytes(inputSplats);

                asset.SetRuntimeData(null, posData, otherData, colorData, shData);
                return asset;
            }
            finally
            {
                if (inputSplats.IsCreated)
                    inputSplats.Dispose();
            }
        }

        private static byte[] CreatePositionBytes(NativeArray<InputSplatData> splats)
        {
            int dataLength = NextMultipleOf(splats.Length * 12, 8);
            byte[] bytes = new byte[dataLength];

            for (int i = 0; i < splats.Length; i++)
            {
                Vector3 p = splats[i].pos;
                int offset = i * 12;
                WriteFloat(bytes, offset + 0, p.x);
                WriteFloat(bytes, offset + 4, p.y);
                WriteFloat(bytes, offset + 8, p.z);
            }

            return bytes;
        }

        private static byte[] CreateOtherBytes(NativeArray<InputSplatData> splats)
        {
            // 4 bytes packed rotation + 12 bytes Float32 scale = 16 bytes per splat.
            int dataLength = NextMultipleOf(splats.Length * 16, 8);
            byte[] bytes = new byte[dataLength];

            for (int i = 0; i < splats.Length; i++)
            {
                InputSplatData s = splats[i];
                int offset = i * 16;

                Quaternion q = s.rot;
                uint encodedRot = EncodeQuatToNorm10(new float4(q.x, q.y, q.z, q.w));
                WriteUInt(bytes, offset + 0, encodedRot);

                WriteFloat(bytes, offset + 4, s.scale.x);
                WriteFloat(bytes, offset + 8, s.scale.y);
                WriteFloat(bytes, offset + 12, s.scale.z);
            }

            return bytes;
        }

        private static byte[] CreateColorBytes(NativeArray<InputSplatData> splats)
        {
            var (width, height) = GaussianSplatAsset.CalcTextureSize(splats.Length);
            byte[] bytes = new byte[width * height * 16];

            for (int i = 0; i < splats.Length; i++)
            {
                InputSplatData s = splats[i];
                int textureIndex = SplatIndexToTextureIndex((uint)i);
                int offset = textureIndex * 16;

                WriteFloat(bytes, offset + 0, s.dc0.x);
                WriteFloat(bytes, offset + 4, s.dc0.y);
                WriteFloat(bytes, offset + 8, s.dc0.z);
                WriteFloat(bytes, offset + 12, s.opacity);
            }

            return bytes;
        }

        private static byte[] CreateSHBytes(NativeArray<InputSplatData> splats)
        {
            int structSize = UnsafeUtility.SizeOf<GaussianSplatAsset.SHTableItemFloat32>();
            byte[] bytes = new byte[splats.Length * structSize];

            for (int i = 0; i < splats.Length; i++)
            {
                InputSplatData s = splats[i];
                GaussianSplatAsset.SHTableItemFloat32 item = new GaussianSplatAsset.SHTableItemFloat32
                {
                    sh1 = ToFloat3(s.sh1),
                    sh2 = ToFloat3(s.sh2),
                    sh3 = ToFloat3(s.sh3),
                    sh4 = ToFloat3(s.sh4),
                    sh5 = ToFloat3(s.sh5),
                    sh6 = ToFloat3(s.sh6),
                    sh7 = ToFloat3(s.sh7),
                    sh8 = ToFloat3(s.sh8),
                    sh9 = ToFloat3(s.sh9),
                    shA = ToFloat3(s.shA),
                    shB = ToFloat3(s.shB),
                    shC = ToFloat3(s.shC),
                    shD = ToFloat3(s.shD),
                    shE = ToFloat3(s.shE),
                    shF = ToFloat3(s.shF),
                    shPadding = default
                };

                WriteStruct(bytes, i * structSize, item);
            }

            return bytes;
        }

        private static float3 ToFloat3(Vector3 v) => new float3(v.x, v.y, v.z);

        private static int SplatIndexToTextureIndex(uint idx)
        {
            uint2 xy = GaussianUtils.DecodeMorton2D_16x16(idx);
            uint width = GaussianSplatAsset.kTextureWidth / 16;
            idx >>= 8;
            uint x = (idx % width) * 16 + xy.x;
            uint y = (idx / width) * 16 + xy.y;
            return (int)(y * GaussianSplatAsset.kTextureWidth + x);
        }

        private static uint EncodeQuatToNorm10(float4 v)
        {
            return (uint)(v.x * 1023.5f) |
                   ((uint)(v.y * 1023.5f) << 10) |
                   ((uint)(v.z * 1023.5f) << 20) |
                   ((uint)(v.w * 3.5f) << 30);
        }

        private static int NextMultipleOf(int size, int multipleOf)
        {
            return (size + multipleOf - 1) / multipleOf * multipleOf;
        }

        private static void WriteFloat(byte[] bytes, int offset, float value)
        {
            byte[] raw = BitConverter.GetBytes(value);
            Buffer.BlockCopy(raw, 0, bytes, offset, 4);
        }

        private static void WriteUInt(byte[] bytes, int offset, uint value)
        {
            byte[] raw = BitConverter.GetBytes(value);
            Buffer.BlockCopy(raw, 0, bytes, offset, 4);
        }

        private static unsafe void WriteStruct<T>(byte[] bytes, int offset, T value) where T : unmanaged
        {
            fixed (byte* dst = bytes)
            {
                UnsafeUtility.CopyStructureToPtr(ref value, dst + offset);
            }
        }
    }
}
