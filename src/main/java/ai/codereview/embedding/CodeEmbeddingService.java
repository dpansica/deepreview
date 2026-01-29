package ai.codereview.embedding;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.nio.LongBuffer;
import java.nio.file.Paths;
import java.util.Map;

public class CodeEmbeddingService {

    private final OrtEnvironment env;
    private final OrtSession session;
    private final HuggingFaceTokenizer tokenizer;

    public CodeEmbeddingService() throws Exception {
        env = OrtEnvironment.getEnvironment();

        session = env.createSession(
                "src/main/resources/models/codebert.onnx",
                new OrtSession.SessionOptions()
        );

        tokenizer = HuggingFaceTokenizer.newInstance(
                Paths.get("src/main/resources/models/codebert-tokenizer/tokenizer.json")
        );
    }

    public float[] embed(String code) throws Exception {

        Encoding enc = tokenizer.encode(code);

        long[] inputIds = enc.getIds();
        long[] attentionMask = enc.getAttentionMask();

        OnnxTensor inputIdsTensor = OnnxTensor.createTensor(
                env, LongBuffer.wrap(inputIds), new long[]{1, inputIds.length}
        );

        OnnxTensor attentionMaskTensor = OnnxTensor.createTensor(
                env, LongBuffer.wrap(attentionMask), new long[]{1, attentionMask.length}
        );

        Map<String, OnnxTensor> inputs = Map.of(
                "input_ids", inputIdsTensor,
                "attention_mask", attentionMaskTensor
        );

        OrtSession.Result result = session.run(inputs);

        float[][][] output = (float[][][]) result.get(0).getValue();

        // CLS embedding → 768
        return output[0][0];
    }
}
