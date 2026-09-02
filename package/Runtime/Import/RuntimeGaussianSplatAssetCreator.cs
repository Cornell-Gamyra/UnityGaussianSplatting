using System;
using System.IO;
using System.IO.Compression;
using System.Threading;
using System.Threading.Tasks;

using GaussianSplatting.Runtime.Import;

using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;


namespace GaussianSplatting.Runtime
{
    /// <summary>
    /// Build-safe runtime creator for GaussianSplatAsset.
    ///
    /// Supports:
    /// 1. Existing synchronous loading for compatibility/fallback.
    /// 2. Background SPZ preparation so file IO, decompression and
    ///    CPU conversion do not block Unity's main/render thread.
    ///
    /// Unity object creation remains on the main thread.
    /// </summary>
    public static class RuntimeGaussianSplatAssetCreator
    {
        private const uint SpzMagic = 0x5053474e;
        private const uint SupportedSpzVersion = 2;

        private const int TextureWidth = 2048;
        private const int TextureBlockHeight = 16;

        // SHTableItemFloat32:
        // 15 float3 SH coefficients + one float3 padding.
        private const int ShFloat3Count = 16;
        private const int ShFloat3Bytes = 12;
        private const int ShStructSize =
            ShFloat3Count * ShFloat3Bytes;


        // ============================================================
        // PREPARED DATA
        // ============================================================

        public sealed class PreparedSplatData
        {
            public int splatCount;

            public float boundsMinX;
            public float boundsMinY;
            public float boundsMinZ;

            public float boundsMaxX;
            public float boundsMaxY;
            public float boundsMaxZ;

            public byte[] positionData;
            public byte[] otherData;
            public byte[] colorData;
            public byte[] shData;
        }


        // ============================================================
        // ORIGINAL SYNCHRONOUS PATH
        // ============================================================

        public static GaussianSplatAsset CreateFromFile(
            string filePath
        )
        {
            if (string.IsNullOrWhiteSpace(filePath))
            {
                throw new ArgumentException(
                    "Splat file path is empty.",
                    nameof(filePath)
                );
            }

            if (!File.Exists(filePath))
            {
                throw new FileNotFoundException(
                    "Splat file was not found.",
                    filePath
                );
            }


            NativeArray<InputSplatData> inputSplats =
                default;


            try
            {
                GaussianFileReader.ReadFile(
                    filePath,
                    out inputSplats
                );


                if (!inputSplats.IsCreated ||
                    inputSplats.Length == 0)
                {
                    throw new Exception(
                        "No splats were read from file: " +
                        filePath
                    );
                }


                if (inputSplats.Length >
                    GaussianSplatAsset.kMaxSplats)
                {
                    throw new Exception(
                        $"Splat count {inputSplats.Length} exceeds max supported count {GaussianSplatAsset.kMaxSplats}."
                    );
                }


                float3 boundsMin =
                    new float3(
                        float.PositiveInfinity,
                        float.PositiveInfinity,
                        float.PositiveInfinity
                    );

                float3 boundsMax =
                    new float3(
                        float.NegativeInfinity,
                        float.NegativeInfinity,
                        float.NegativeInfinity
                    );


                for (int i = 0; i < inputSplats.Length; i++)
                {
                    Vector3 p =
                        inputSplats[i].pos;

                    float3 fp =
                        new float3(
                            p.x,
                            p.y,
                            p.z
                        );

                    boundsMin =
                        math.min(
                            boundsMin,
                            fp
                        );

                    boundsMax =
                        math.max(
                            boundsMax,
                            fp
                        );
                }


                GaussianSplatAsset asset =
                    ScriptableObject.CreateInstance<
                        GaussianSplatAsset
                    >();


                asset.name =
                    Path.GetFileNameWithoutExtension(
                        filePath
                    );


                asset.Initialize(
                    inputSplats.Length,
                    GaussianSplatAsset.VectorFormat.Float32,
                    GaussianSplatAsset.VectorFormat.Float32,
                    GaussianSplatAsset.ColorFormat.Float32x4,
                    GaussianSplatAsset.SHFormat.Float32,
                    boundsMin,
                    boundsMax,
                    null
                );


                asset.SetDataHash(
                    new Hash128(
                        (uint)inputSplats.Length,
                        GaussianSplatAsset.kCurrentVersion,
                        (uint)filePath.GetHashCode(),
                        (uint)DateTime.UtcNow.Ticks
                    )
                );


                byte[] posData =
                    CreatePositionBytes(
                        inputSplats
                    );

                byte[] otherData =
                    CreateOtherBytes(
                        inputSplats
                    );

                byte[] colorData =
                    CreateColorBytes(
                        inputSplats
                    );

                byte[] shData =
                    CreateSHBytes(
                        inputSplats
                    );


                asset.SetRuntimeData(
                    null,
                    posData,
                    otherData,
                    colorData,
                    shData
                );


                return asset;
            }
            finally
            {
                if (inputSplats.IsCreated)
                {
                    inputSplats.Dispose();
                }
            }
        }


        // ============================================================
        // ASYNC SPZ PATH
        // ============================================================

        /// <summary>
        /// Reads, decompresses and prepares an SPZ on a worker thread.
        ///
        /// Does NOT create UnityEngine.Object instances.
        /// </summary>
        public static Task<PreparedSplatData> PrepareSpzAsync(
            string filePath,
            CancellationToken cancellationToken = default
        )
        {
            if (string.IsNullOrWhiteSpace(filePath))
            {
                throw new ArgumentException(
                    "Splat file path is empty.",
                    nameof(filePath)
                );
            }


            if (!File.Exists(filePath))
            {
                throw new FileNotFoundException(
                    "Splat file was not found.",
                    filePath
                );
            }


            string extension =
                Path.GetExtension(filePath)
                    .ToLowerInvariant();


            if (extension != ".spz")
            {
                throw new NotSupportedException(
                    "Async runtime preparation currently supports .spz only."
                );
            }


            cancellationToken.ThrowIfCancellationRequested();


            return Task.Run(
                () =>
                    PrepareSpzBackground(
                        filePath,
                        cancellationToken
                    ),
                cancellationToken
            );
        }


        /// <summary>
        /// Creates the Unity GaussianSplatAsset from data already
        /// prepared on the worker thread.
        ///
        /// MUST be called from Unity's main thread.
        /// </summary>
        public static GaussianSplatAsset CreateAssetFromPreparedData(
            string filePath,
            PreparedSplatData prepared
        )
        {
            if (prepared == null)
            {
                throw new ArgumentNullException(
                    nameof(prepared)
                );
            }


            if (prepared.splatCount <= 0)
            {
                throw new Exception(
                    "Prepared splat data contains no splats."
                );
            }


            if (prepared.splatCount >
                GaussianSplatAsset.kMaxSplats)
            {
                throw new Exception(
                    $"Splat count {prepared.splatCount} exceeds max supported count {GaussianSplatAsset.kMaxSplats}."
                );
            }


            if (prepared.positionData == null ||
                prepared.otherData == null ||
                prepared.colorData == null ||
                prepared.shData == null)
            {
                throw new Exception(
                    "Prepared splat data is incomplete."
                );
            }


            GaussianSplatAsset asset =
                ScriptableObject.CreateInstance<
                    GaussianSplatAsset
                >();


            asset.name =
                Path.GetFileNameWithoutExtension(
                    filePath
                );


            Vector3 boundsMin =
                new Vector3(
                    prepared.boundsMinX,
                    prepared.boundsMinY,
                    prepared.boundsMinZ
                );


            Vector3 boundsMax =
                new Vector3(
                    prepared.boundsMaxX,
                    prepared.boundsMaxY,
                    prepared.boundsMaxZ
                );


            asset.Initialize(
                prepared.splatCount,
                GaussianSplatAsset.VectorFormat.Float32,
                GaussianSplatAsset.VectorFormat.Float32,
                GaussianSplatAsset.ColorFormat.Float32x4,
                GaussianSplatAsset.SHFormat.Float32,
                boundsMin,
                boundsMax,
                null
            );


            asset.SetDataHash(
                new Hash128(
                    (uint)prepared.splatCount,
                    GaussianSplatAsset.kCurrentVersion,
                    (uint)filePath.GetHashCode(),
                    (uint)DateTime.UtcNow.Ticks
                )
            );


            asset.SetRuntimeData(
                null,
                prepared.positionData,
                prepared.otherData,
                prepared.colorData,
                prepared.shData
            );


            return asset;
        }


        // ============================================================
        // BACKGROUND SPZ PREPARATION
        // ============================================================

        private static unsafe PreparedSplatData PrepareSpzBackground(
            string filePath,
            CancellationToken cancellationToken
        )
        {
            cancellationToken.ThrowIfCancellationRequested();


            using FileStream fileStream =
                File.OpenRead(
                    filePath
                );


            using GZipStream gzip =
                new GZipStream(
                    fileStream,
                    CompressionMode.Decompress,
                    leaveOpen: false
                );


            // --------------------------------------------------------
            // HEADER
            // --------------------------------------------------------

            byte[] header =
                new byte[16];


            ReadExactly(
                gzip,
                header,
                cancellationToken
            );


            uint magic =
                ReadUInt32LittleEndian(
                    header,
                    0
                );


            uint version =
                ReadUInt32LittleEndian(
                    header,
                    4
                );


            uint pointCount =
                ReadUInt32LittleEndian(
                    header,
                    8
                );


            uint packedHeader =
                ReadUInt32LittleEndian(
                    header,
                    12
                );


            if (magic != SpzMagic)
            {
                throw new IOException(
                    $"SPZ {filePath} has invalid header magic."
                );
            }


            if (version != SupportedSpzVersion)
            {
                throw new IOException(
                    $"SPZ version {version} is not supported by this runtime loader."
                );
            }


            int splatCount =
                checked(
                    (int)pointCount
                );


            if (splatCount < 1 ||
                splatCount >
                GaussianSplatAsset.kMaxSplats)
            {
                throw new IOException(
                    $"SPZ splat count is out of range: {splatCount}"
                );
            }


            int shLevel =
                (int)(
                    packedHeader &
                    0xFF
                );


            int fractBits =
                (int)(
                    (packedHeader >> 8) &
                    0xFF
                );


            if (shLevel < 0 ||
                shLevel > 3)
            {
                throw new IOException(
                    $"SPZ SH level is out of range: {shLevel}"
                );
            }


            if (fractBits < 0 ||
                fractBits > 24)
            {
                throw new IOException(
                    $"SPZ fractional bits are out of range: {fractBits}"
                );
            }


            int shCoeffs =
                SHCoeffsForLevel(
                    shLevel
                );


            cancellationToken.ThrowIfCancellationRequested();


            // --------------------------------------------------------
            // READ PACKED SPZ ARRAYS
            // --------------------------------------------------------

            byte[] packedPos =
                new byte[
                    checked(
                        splatCount * 9
                    )
                ];


            byte[] packedAlpha =
                new byte[
                    splatCount
                ];


            byte[] packedColor =
                new byte[
                    checked(
                        splatCount * 3
                    )
                ];


            byte[] packedScale =
                new byte[
                    checked(
                        splatCount * 3
                    )
                ];


            byte[] packedRotation =
                new byte[
                    checked(
                        splatCount * 3
                    )
                ];


            byte[] packedSh =
                new byte[
                    checked(
                        splatCount *
                        3 *
                        shCoeffs
                    )
                ];


            ReadExactly(
                gzip,
                packedPos,
                cancellationToken
            );


            ReadExactly(
                gzip,
                packedAlpha,
                cancellationToken
            );


            ReadExactly(
                gzip,
                packedColor,
                cancellationToken
            );


            ReadExactly(
                gzip,
                packedScale,
                cancellationToken
            );


            ReadExactly(
                gzip,
                packedRotation,
                cancellationToken
            );


            if (packedSh.Length > 0)
            {
                ReadExactly(
                    gzip,
                    packedSh,
                    cancellationToken
                );
            }


            cancellationToken.ThrowIfCancellationRequested();


            // --------------------------------------------------------
            // FINAL RENDERER DATA ARRAYS
            // --------------------------------------------------------

            int positionLength =
                NextMultipleOf(
                    checked(
                        splatCount * 12
                    ),
                    8
                );


            int otherLength =
                NextMultipleOf(
                    checked(
                        splatCount * 16
                    ),
                    8
                );


            CalculateTextureSize(
                splatCount,
                out int colorWidth,
                out int colorHeight
            );


            int colorLength =
                checked(
                    colorWidth *
                    colorHeight *
                    16
                );


            int shLength =
                checked(
                    splatCount *
                    ShStructSize
                );


            byte[] positionData =
                new byte[
                    positionLength
                ];


            byte[] otherData =
                new byte[
                    otherLength
                ];


            byte[] colorData =
                new byte[
                    colorLength
                ];


            byte[] shData =
                new byte[
                    shLength
                ];


            float boundsMinX =
                float.PositiveInfinity;

            float boundsMinY =
                float.PositiveInfinity;

            float boundsMinZ =
                float.PositiveInfinity;


            float boundsMaxX =
                float.NegativeInfinity;

            float boundsMaxY =
                float.NegativeInfinity;

            float boundsMaxZ =
                float.NegativeInfinity;


            float fractScale =
                1.0f /
                (1 << fractBits);


            cancellationToken.ThrowIfCancellationRequested();


            // Pin each final output array once.
            fixed (byte* positionPtr = positionData)
            fixed (byte* otherPtr = otherData)
            fixed (byte* colorPtr = colorData)
            fixed (byte* shPtr = shData)
            {
                for (
                    int i = 0;
                    i < splatCount;
                    i++
                )
                {
                    // Check cancellation periodically without adding
                    // meaningful overhead to every splat.
                    if ((i & 4095) == 0)
                    {
                        cancellationToken
                            .ThrowIfCancellationRequested();
                    }


                    // =================================================
                    // POSITION
                    // =================================================

                    int positionIndex =
                        i * 9;


                    float px =
                        Unpack24BitSigned(
                            packedPos,
                            positionIndex + 0
                        )
                        *
                        fractScale;


                    float py =
                        Unpack24BitSigned(
                            packedPos,
                            positionIndex + 3
                        )
                        *
                        fractScale;


                    float pz =
                        Unpack24BitSigned(
                            packedPos,
                            positionIndex + 6
                        )
                        *
                        fractScale;


                    int finalPositionOffset =
                        i * 12;


                    *(float*)(
                        positionPtr +
                        finalPositionOffset +
                        0
                    ) =
                        px;


                    *(float*)(
                        positionPtr +
                        finalPositionOffset +
                        4
                    ) =
                        py;


                    *(float*)(
                        positionPtr +
                        finalPositionOffset +
                        8
                    ) =
                        pz;


                    boundsMinX =
                        math.min(
                            boundsMinX,
                            px
                        );

                    boundsMinY =
                        math.min(
                            boundsMinY,
                            py
                        );

                    boundsMinZ =
                        math.min(
                            boundsMinZ,
                            pz
                        );


                    boundsMaxX =
                        math.max(
                            boundsMaxX,
                            px
                        );

                    boundsMaxY =
                        math.max(
                            boundsMaxY,
                            py
                        );

                    boundsMaxZ =
                        math.max(
                            boundsMaxZ,
                            pz
                        );


                    // =================================================
                    // SCALE
                    // =================================================

                    int scaleIndex =
                        i * 3;


                    float3 logScale =
                        new float3(
                            packedScale[
                                scaleIndex + 0
                            ] / 16.0f - 10.0f,

                            packedScale[
                                scaleIndex + 1
                            ] / 16.0f - 10.0f,

                            packedScale[
                                scaleIndex + 2
                            ] / 16.0f - 10.0f
                        );


                    float3 scale =
                        GaussianUtils.LinearScale(
                            logScale
                        );


                    // =================================================
                    // ROTATION
                    // =================================================

                    int rotationIndex =
                        i * 3;


                    float3 xyz =
                        new float3(
                            packedRotation[
                                rotationIndex + 0
                            ],

                            packedRotation[
                                rotationIndex + 1
                            ],

                            packedRotation[
                                rotationIndex + 2
                            ]
                        )
                        *
                        (1.0f / 127.5f)
                        -
                        new float3(
                            1.0f
                        );


                    float w =
                        math.sqrt(
                            math.max(
                                0.0f,
                                1.0f -
                                math.lengthsq(
                                    xyz
                                )
                            )
                        );


                    float4 q =
                        math.normalize(
                            new float4(
                                xyz,
                                w
                            )
                        );


                    float4 packedQuaternion =
                        GaussianUtils.PackSmallest3Rotation(
                            q
                        );


                    uint encodedRotation =
                        EncodeQuatToNorm10(
                            packedQuaternion
                        );


                    int otherOffset =
                        i * 16;


                    *(uint*)(
                        otherPtr +
                        otherOffset
                    ) =
                        encodedRotation;


                    *(float*)(
                        otherPtr +
                        otherOffset +
                        4
                    ) =
                        scale.x;


                    *(float*)(
                        otherPtr +
                        otherOffset +
                        8
                    ) =
                        scale.y;


                    *(float*)(
                        otherPtr +
                        otherOffset +
                        12
                    ) =
                        scale.z;


                    // =================================================
                    // COLOR + OPACITY
                    // =================================================

                    int colorSourceIndex =
                        i * 3;


                    float3 dc0 =
                        new float3(
                            packedColor[
                                colorSourceIndex + 0
                            ],

                            packedColor[
                                colorSourceIndex + 1
                            ],

                            packedColor[
                                colorSourceIndex + 2
                            ]
                        );


                    dc0 =
                        dc0 / 255.0f -
                        new float3(
                            0.5f
                        );


                    dc0 /=
                        0.15f;


                    float3 color =
                        GaussianUtils.SH0ToColor(
                            dc0
                        );


                    float opacity =
                        packedAlpha[i] /
                        255.0f;


                    int textureIndex =
                        SplatIndexToTextureIndexManaged(
                            (uint)i
                        );


                    int finalColorOffset =
                        textureIndex *
                        16;


                    *(float*)(
                        colorPtr +
                        finalColorOffset +
                        0
                    ) =
                        color.x;


                    *(float*)(
                        colorPtr +
                        finalColorOffset +
                        4
                    ) =
                        color.y;


                    *(float*)(
                        colorPtr +
                        finalColorOffset +
                        8
                    ) =
                        color.z;


                    *(float*)(
                        colorPtr +
                        finalColorOffset +
                        12
                    ) =
                        opacity;


                    // =================================================
                    // SH
                    // =================================================

                    int finalShOffset =
                        i *
                        ShStructSize;


                    int shSourceBase =
                        i *
                        shCoeffs *
                        3;


                    for (
                        int coefficient = 0;
                        coefficient < 15;
                        coefficient++
                    )
                    {
                        float shX =
                            0.0f;

                        float shY =
                            0.0f;

                        float shZ =
                            0.0f;


                        if (coefficient < shCoeffs)
                        {
                            int source =
                                shSourceBase +
                                coefficient *
                                3;


                            shX =
                                (
                                    packedSh[
                                        source + 0
                                    ] -
                                    128.0f
                                )
                                /
                                128.0f;


                            shY =
                                (
                                    packedSh[
                                        source + 1
                                    ] -
                                    128.0f
                                )
                                /
                                128.0f;


                            shZ =
                                (
                                    packedSh[
                                        source + 2
                                    ] -
                                    128.0f
                                )
                                /
                                128.0f;
                        }


                        int coefficientOffset =
                            finalShOffset +
                            coefficient *
                            12;


                        *(float*)(
                            shPtr +
                            coefficientOffset +
                            0
                        ) =
                            shX;


                        *(float*)(
                            shPtr +
                            coefficientOffset +
                            4
                        ) =
                            shY;


                        *(float*)(
                            shPtr +
                            coefficientOffset +
                            8
                        ) =
                            shZ;
                    }
                }
            }


            cancellationToken.ThrowIfCancellationRequested();


            return new PreparedSplatData
            {
                splatCount =
                    splatCount,

                boundsMinX =
                    boundsMinX,

                boundsMinY =
                    boundsMinY,

                boundsMinZ =
                    boundsMinZ,

                boundsMaxX =
                    boundsMaxX,

                boundsMaxY =
                    boundsMaxY,

                boundsMaxZ =
                    boundsMaxZ,

                positionData =
                    positionData,

                otherData =
                    otherData,

                colorData =
                    colorData,

                shData =
                    shData
            };
        }


        // ============================================================
        // SYNCHRONOUS DATA BUILDERS
        // ============================================================

        private static byte[] CreatePositionBytes(
            NativeArray<InputSplatData> splats
        )
        {
            int dataLength =
                NextMultipleOf(
                    splats.Length * 12,
                    8
                );


            byte[] bytes =
                new byte[
                    dataLength
                ];


            for (
                int i = 0;
                i < splats.Length;
                i++
            )
            {
                Vector3 p =
                    splats[i].pos;


                int offset =
                    i * 12;


                WriteFloat(
                    bytes,
                    offset + 0,
                    p.x
                );

                WriteFloat(
                    bytes,
                    offset + 4,
                    p.y
                );

                WriteFloat(
                    bytes,
                    offset + 8,
                    p.z
                );
            }


            return bytes;
        }


        private static byte[] CreateOtherBytes(
            NativeArray<InputSplatData> splats
        )
        {
            int dataLength =
                NextMultipleOf(
                    splats.Length * 16,
                    8
                );


            byte[] bytes =
                new byte[
                    dataLength
                ];


            for (
                int i = 0;
                i < splats.Length;
                i++
            )
            {
                InputSplatData s =
                    splats[i];


                int offset =
                    i * 16;


                Quaternion q =
                    s.rot;


                uint encodedRot =
                    EncodeQuatToNorm10(
                        new float4(
                            q.x,
                            q.y,
                            q.z,
                            q.w
                        )
                    );


                WriteUInt(
                    bytes,
                    offset + 0,
                    encodedRot
                );


                WriteFloat(
                    bytes,
                    offset + 4,
                    s.scale.x
                );


                WriteFloat(
                    bytes,
                    offset + 8,
                    s.scale.y
                );


                WriteFloat(
                    bytes,
                    offset + 12,
                    s.scale.z
                );
            }


            return bytes;
        }


        private static byte[] CreateColorBytes(
            NativeArray<InputSplatData> splats
        )
        {
            var (width, height) =
                GaussianSplatAsset.CalcTextureSize(
                    splats.Length
                );


            byte[] bytes =
                new byte[
                    width *
                    height *
                    16
                ];


            for (
                int i = 0;
                i < splats.Length;
                i++
            )
            {
                InputSplatData s =
                    splats[i];


                int textureIndex =
                    SplatIndexToTextureIndex(
                        (uint)i
                    );


                int offset =
                    textureIndex *
                    16;


                WriteFloat(
                    bytes,
                    offset + 0,
                    s.dc0.x
                );


                WriteFloat(
                    bytes,
                    offset + 4,
                    s.dc0.y
                );


                WriteFloat(
                    bytes,
                    offset + 8,
                    s.dc0.z
                );


                WriteFloat(
                    bytes,
                    offset + 12,
                    s.opacity
                );
            }


            return bytes;
        }


        private static unsafe byte[] CreateSHBytes(
            NativeArray<InputSplatData> splats
        )
        {
            int structSize =
                UnsafeUtility.SizeOf<
                    GaussianSplatAsset.SHTableItemFloat32
                >();


            byte[] bytes =
                new byte[
                    splats.Length *
                    structSize
                ];


            fixed (byte* destination = bytes)
            {
                for (
                    int i = 0;
                    i < splats.Length;
                    i++
                )
                {
                    InputSplatData s =
                        splats[i];


                    GaussianSplatAsset.SHTableItemFloat32 item =
                        new GaussianSplatAsset.SHTableItemFloat32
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


                    UnsafeUtility.CopyStructureToPtr(
                        ref item,
                        destination +
                        i *
                        structSize
                    );
                }
            }


            return bytes;
        }


        // ============================================================
        // HELPERS
        // ============================================================

        private static int SHCoeffsForLevel(
            int level
        )
        {
            return level switch
            {
                0 => 0,
                1 => 3,
                2 => 8,
                3 => 15,
                _ => 0
            };
        }


        private static void ReadExactly(
            Stream stream,
            byte[] buffer,
            CancellationToken cancellationToken
        )
        {
            int totalRead =
                0;


            while (totalRead < buffer.Length)
            {
                cancellationToken
                    .ThrowIfCancellationRequested();


                int read =
                    stream.Read(
                        buffer,
                        totalRead,
                        buffer.Length -
                        totalRead
                    );


                if (read <= 0)
                {
                    throw new EndOfStreamException(
                        "SPZ file ended before all expected data was read."
                    );
                }


                totalRead +=
                    read;
            }
        }


        private static uint ReadUInt32LittleEndian(
            byte[] bytes,
            int offset
        )
        {
            return
                (uint)bytes[offset + 0]
                |
                ((uint)bytes[offset + 1] << 8)
                |
                ((uint)bytes[offset + 2] << 16)
                |
                ((uint)bytes[offset + 3] << 24);
        }


        private static int Unpack24BitSigned(
            byte[] bytes,
            int offset
        )
        {
            int value =
                bytes[offset + 0]
                |
                (bytes[offset + 1] << 8)
                |
                (bytes[offset + 2] << 16);


            if (
                (value & 0x800000) != 0
            )
            {
                value |=
                    unchecked(
                        (int)0xFF000000
                    );
            }


            return value;
        }


        private static void CalculateTextureSize(
            int splatCount,
            out int width,
            out int height
        )
        {
            width =
                TextureWidth;


            height =
                Math.Max(
                    1,
                    (
                        splatCount +
                        width -
                        1
                    )
                    /
                    width
                );


            height =
                (
                    height +
                    TextureBlockHeight -
                    1
                )
                /
                TextureBlockHeight
                *
                TextureBlockHeight;
        }


        private static int SplatIndexToTextureIndexManaged(
            uint idx
        )
        {
            uint t =
                idx;


            t =
                (t & 0xFF)
                |
                (
                    (t & 0xFE)
                    << 7
                );


            t &=
                0x5555;


            t =
                (
                    t ^
                    (t >> 1)
                )
                &
                0x3333;


            t =
                (
                    t ^
                    (t >> 2)
                )
                &
                0x0f0f;


            uint xWithinTile =
                t &
                0xF;


            uint yWithinTile =
                t >>
                8;


            uint widthInTiles =
                TextureWidth /
                16;


            idx >>=
                8;


            uint x =
                (
                    idx %
                    widthInTiles
                )
                *
                16
                +
                xWithinTile;


            uint y =
                (
                    idx /
                    widthInTiles
                )
                *
                16
                +
                yWithinTile;


            return
                (int)(
                    y *
                    TextureWidth +
                    x
                );
        }


        private static float3 ToFloat3(
            Vector3 v
        )
        {
            return new float3(
                v.x,
                v.y,
                v.z
            );
        }


        private static int SplatIndexToTextureIndex(
            uint idx
        )
        {
            uint2 xy =
                GaussianUtils.DecodeMorton2D_16x16(
                    idx
                );


            uint width =
                GaussianSplatAsset.kTextureWidth /
                16;


            idx >>=
                8;


            uint x =
                (
                    idx %
                    width
                )
                *
                16
                +
                xy.x;


            uint y =
                (
                    idx /
                    width
                )
                *
                16
                +
                xy.y;


            return
                (int)(
                    y *
                    GaussianSplatAsset.kTextureWidth +
                    x
                );
        }


        private static uint EncodeQuatToNorm10(
            float4 v
        )
        {
            return
                (uint)(
                    v.x *
                    1023.5f
                )
                |
                (
                    (uint)(
                        v.y *
                        1023.5f
                    )
                    << 10
                )
                |
                (
                    (uint)(
                        v.z *
                        1023.5f
                    )
                    << 20
                )
                |
                (
                    (uint)(
                        v.w *
                        3.5f
                    )
                    << 30
                );
        }


        private static int NextMultipleOf(
            int size,
            int multipleOf
        )
        {
            return
                (
                    size +
                    multipleOf -
                    1
                )
                /
                multipleOf
                *
                multipleOf;
        }


        private static unsafe void WriteFloat(
            byte[] bytes,
            int offset,
            float value
        )
        {
            fixed (byte* ptr = bytes)
            {
                *(float*)(
                    ptr +
                    offset
                ) =
                    value;
            }
        }


        private static unsafe void WriteUInt(
            byte[] bytes,
            int offset,
            uint value
        )
        {
            fixed (byte* ptr = bytes)
            {
                *(uint*)(
                    ptr +
                    offset
                ) =
                    value;
            }
        }
    }
}