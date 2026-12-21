import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/** Basic RAG: load .txt files, chunk, embed, retrieve, ask the LLM. */
public class Rag {
    static final String OLLAMA = "http://localhost:11434/api/";
    static final HttpClient HTTP = HttpClient.newHttpClient();
    static final ObjectMapper JSON = new ObjectMapper();

    static final String QDRANT = "http://localhost:6333/collections/docs";

    record Chunk(String source, String text, double[] vector) {}

    static JsonNode post(String endpoint, Object body) throws IOException, InterruptedException {
        HttpRequest request = HttpRequest.newBuilder(URI.create(OLLAMA + endpoint))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(body)))
                .build();
        HttpResponse<String> response = HTTP.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) {
            throw new IOException("Ollama error: " + response.body());
        }
        return JSON.readTree(response.body());
    }

    static double[] embed(String text) throws IOException, InterruptedException {
        JsonNode values = post("embed", Map.of("model", "nomic-embed-text", "input", text))
                .get("embeddings").get(0);
        double[] vector = new double[values.size()];
        for (int i = 0; i < vector.length; i++) vector[i] = values.get(i).asDouble();
        return vector;
    }

    static JsonNode qdrant(String method, String path, Object body)
            throws IOException, InterruptedException {
        HttpRequest request = HttpRequest.newBuilder(URI.create(QDRANT + path))
                .header("Content-Type", "application/json")
                .method(method, body == null
                        ? HttpRequest.BodyPublishers.noBody()
                        : HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(body)))
                .build();
        HttpResponse<String> response = HTTP.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) {
            throw new IOException("Qdrant error: " + response.body());
        }
        return JSON.readTree(response.body()).get("result");
    }

    /** Creates the collection and saves all chunks in it. */
    static void index(List<Chunk> chunks) throws IOException, InterruptedException {
        qdrant("PUT", "", Map.of("vectors",
                Map.of("size", chunks.get(0).vector().length, "distance", "Cosine")));
        List<Object> points = new ArrayList<>();
        for (Chunk c : chunks) {
            points.add(Map.of(
                    "id", points.size() + 1,
                    "vector", c.vector(),
                    "payload", Map.of("source", c.source(), "text", c.text())));
        }
        qdrant("PUT", "/points?wait=true", Map.of("points", points));
    }

    static List<Chunk> loadChunks(Path dir) throws IOException, InterruptedException {
        List<Chunk> chunks = new ArrayList<>();
        try (DirectoryStream<Path> files = Files.newDirectoryStream(dir, "*.txt")) {
            for (Path file : files) {
                String text = Files.readString(file);
                // 500-character chunks with 100 characters of overlap
                for (int i = 0; i < text.length(); i += 400) {
                    String piece = text.substring(i, Math.min(i + 500, text.length()));
                    chunks.add(new Chunk(file.getFileName().toString(), piece, embed(piece)));
                }
            }
        }
        return chunks;
    }

    static String answer(String question) throws IOException, InterruptedException {
        JsonNode hits = qdrant("POST", "/points/query",
                Map.of("query", embed(question), "limit", 3, "with_payload", true))
                .get("points");
        StringBuilder context = new StringBuilder();
        for (JsonNode hit : hits) {
            JsonNode payload = hit.get("payload");
            context.append('[').append(payload.get("source").asText()).append("]\n")
                    .append(payload.get("text").asText()).append("\n\n");
        }

        String prompt = "Answer using only the context below. If the answer isn't there, "
                + "say you don't know.\n\nContext:\n" + context + "Question: " + question;

        return post("chat", Map.of(
                "model", "llama3.2",
                "stream", false,
                "messages", List.of(Map.of("role", "user", "content", prompt))))
                .get("message").get("content").asText();
    }

    public static void main(String[] args) throws Exception {
        boolean exists = qdrant("GET", "/exists", null).get("exists").asBoolean();
        boolean reindex = args.length > 0 && args[0].equals("reindex");
        if (!exists || reindex) {
            List<Chunk> chunks = loadChunks(Path.of("docs"));
            if (chunks.isEmpty()) {
                System.out.println("Add .txt files to the docs folder.");
                return;
            }
            if (exists) qdrant("DELETE", "", null);
            index(chunks);
            System.out.println("Saved " + chunks.size() + " chunks to Qdrant.");
        }
        System.out.println("Ready. Type 'exit' to quit.");
        Scanner in = new Scanner(System.in);
        while (true) {
            System.out.print("\nYou: ");
            if (!in.hasNextLine()) break;
            String question = in.nextLine().trim();
            if (question.equalsIgnoreCase("exit")) break;
            if (!question.isEmpty()) System.out.println("\nBot: " + answer(question));
        }
    }
}
