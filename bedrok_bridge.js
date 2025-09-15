import { MongoClient } from "mongodb";
import { Pinecone } from "@pinecone-database/pinecone";
import * as dotenv from "dotenv";
import { BedrockRuntimeClient, InvokeModelCommand } from "@aws-sdk/client-bedrock-runtime";

dotenv.config();

// ---------- CONFIG ----------
const MONGO_URI = process.env.MONGO_URI;
const MONGO_DB = process.env.MONGO_DB;
const COLLECTIONS = ["active_users","customer_master"];
//const COLLECTIONS = ["appointments","doctors","patients"];

const PINECONE_API_KEY = process.env.PINECONE_API_KEY;
//const PINECONE_INDEX = "clinicdata3";
const PINECONE_INDEX = "testsales";

const AWS_REGION = process.env.AWS_REGION;
const AWS_ACCESS_KEY_ID = process.env.AWS_ACCESS_KEY_ID;
const AWS_SECRET_ACCESS_KEY = process.env.AWS_SECRET_ACCESS_KEY;

const EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0";
const EMBEDDING_DIM = 1024;

// Performance tuning parameters
const BATCH_SIZE = 100; // Number of documents to process in a batch
const CONCURRENT_BATCHES = 5; // Number of batches to process concurrently
const RATE_LIMIT_DELAY = 100; // Delay between batches in ms (to respect API rate limits)

// ---------- INIT ----------
const mongo = new MongoClient(MONGO_URI);
const pc = new Pinecone({ apiKey: PINECONE_API_KEY });
const index = pc.index(PINECONE_INDEX);

const bedrock = new BedrockRuntimeClient({
  region: AWS_REGION,
  credentials: {
    accessKeyId: AWS_ACCESS_KEY_ID,
    secretAccessKey: AWS_SECRET_ACCESS_KEY,
  },
});

// ---------- HELPERS ----------
async function generateEmbeddings(texts) {
  // Process multiple texts in parallel for better throughput
  const embeddingPromises = texts.map(async (text) => {
    const command = new InvokeModelCommand({
      modelId: EMBEDDING_MODEL,
      body: JSON.stringify({
        inputText: text,
      }),
      contentType: "application/json",
      accept: "application/json",
    });

    try {
      const response = await bedrock.send(command);
      const result = JSON.parse(new TextDecoder().decode(response.body));
      const embedding = result?.embedding;
      
      if (!embedding) {
        console.error("No embedding returned from Bedrock for text:", text.substring(0, 100));
        return null;
      }
      
      return embedding;
    } catch (error) {
      console.error("Error generating embedding:", error);
      return null;
    }
  });

  const embeddings = await Promise.all(embeddingPromises);
  return embeddings.filter(embedding => embedding !== null);
}

function docToText(collection, doc) {
  const copy = { ...doc };
  delete copy._id;
  return (
    `Collection: ${collection}\n` +
    Object.entries(copy)
      .map(([k, v]) => `${k}: ${v}`)
      .join("\n")
  );
}

function makeVectorId(collection, mongoId, chunkIdx = 0) {
  return `${collection}::${mongoId}::${chunkIdx}`;
}

// ---------- BATCH UPSERT ----------
async function upsertDocumentsBatch(collection, docs) {
  if (docs.length === 0) return;

  // Prepare texts for embedding
  const texts = docs.map(doc => docToText(collection, doc));
  
  // Generate embeddings in batch
  const embeddings = await generateEmbeddings(texts);
  
  if (embeddings.length !== docs.length) {
    console.warn(`Some embeddings failed for batch of ${docs.length} documents`);
  }
  
  // Prepare vectors for Pinecone
  const vectors = [];
  for (let i = 0; i < docs.length; i++) {
    if (embeddings[i]) {
      const mongoId = docs[i]._id.toString();
      const text = texts[i];
      
      vectors.push({
        id: makeVectorId(collection, mongoId, 0),
        values: embeddings[i],
        metadata: { 
          collection, 
          mongoId, 
          text_preview: text.slice(0, 200) 
        },
      });
    }
  }
  
  // Upsert to Pinecone in batches of 100 (Pinecone's maximum per request)
  const pineconeBatchSize = 100;
  for (let i = 0; i < vectors.length; i += pineconeBatchSize) {
    const batch = vectors.slice(i, i + pineconeBatchSize);
    try {
      await index.upsert(batch);
      console.log(`Upserted batch of ${batch.length} vectors from ${collection}`);
    } catch (error) {
      console.error("Error upserting batch to Pinecone:", error);
    }
  }
}

// ---------- BATCH DELETE ----------
async function deleteDocumentsBatch(collection, mongoIds) {
  if (mongoIds.length === 0) return;
  
  const vectorIds = mongoIds.map(id => makeVectorId(collection, id, 0));
  
  // Pinecone delete API can handle multiple IDs at once
  try {
    await index.deleteMany(vectorIds);
    console.log(`Deleted ${mongoIds.length} documents from ${collection} in Pinecone`);
  } catch (error) {
    console.error("Error deleting documents from Pinecone:", error);
  }
}

// ---------- FULL REINDEX WITH BATCH PROCESSING ----------
async function fullReindex() {
  const db = mongo.db(MONGO_DB);
  
  for (const coll of COLLECTIONS) {
    console.log(`Starting reindex of collection: ${coll}`);
    
    // Get total count for progress tracking
    const totalCount = await db.collection(coll).countDocuments();
    console.log(`Total documents to process: ${totalCount}`);
    
    let processed = 0;
    let lastId = null;
    
    // Process in batches
    while (processed < totalCount) {
      // Build query to fetch documents in batches
      let query = {};
      if (lastId) {
        query = { _id: { $gt: lastId } };
      }
      
      // Fetch documents
      const docs = await db.collection(coll)
        .find(query)
        .sort({ _id: 1 })
        .limit(BATCH_SIZE)
        .toArray();
      
      if (docs.length === 0) break;
      
      // Process this batch
      await upsertDocumentsBatch(coll, docs);
      
      // Update progress
      processed += docs.length;
      lastId = docs[docs.length - 1]._id;
      
      console.log(`Processed ${processed}/${totalCount} documents from ${coll}`);
      
      // Add a small delay to respect rate limits
      if (processed < totalCount) {
        await new Promise(resolve => setTimeout(resolve, RATE_LIMIT_DELAY));
      }
    }
    
    console.log(`Completed reindex of collection: ${coll}`);
  }
}

// ---------- CHANGE STREAM WITH BUFFERING ----------
async function runChangeStream() {
  const db = mongo.db(MONGO_DB);
  const stream = db.watch([], { fullDocument: "updateLookup" });
  
  // Buffers for batching changes
  const upsertBuffer = new Map(); // collection -> documents
  const deleteBuffer = new Map(); // collection -> document IDs
  let changeTimer = null;
  
  // Process buffered changes
  const processBufferedChanges = async () => {
    changeTimer = null;
    
    // Process upserts
    for (const [collection, docs] of upsertBuffer.entries()) {
      if (docs.length > 0) {
        await upsertDocumentsBatch(collection, Array.from(docs));
        upsertBuffer.set(collection, []);
      }
    }
    
    // Process deletes
    for (const [collection, ids] of deleteBuffer.entries()) {
      if (ids.length > 0) {
        await deleteDocumentsBatch(collection, Array.from(ids));
        deleteBuffer.set(collection, []);
      }
    }
  };
  
  // Initialize buffers for each collection
  for (const coll of COLLECTIONS) {
    upsertBuffer.set(coll, []);
    deleteBuffer.set(coll, []);
  }
  
  console.log("Listening for MongoDB changes...");
  
  for await (const change of stream) {
    const { operationType, ns, fullDocument, documentKey } = change;
    const coll = ns.coll;
    
    if (!COLLECTIONS.includes(coll)) continue;
    
    // Add to appropriate buffer
    if (["insert", "update", "replace"].includes(operationType)) {
      if (fullDocument) {
        upsertBuffer.get(coll).push(fullDocument);
      }
    } else if (operationType === "delete") {
      deleteBuffer.get(coll).push(documentKey._id.toString());
    }
    
    // If buffer reaches batch size, process immediately
    if (upsertBuffer.get(coll).length >= BATCH_SIZE || 
        deleteBuffer.get(coll).length >= BATCH_SIZE) {
      if (changeTimer) {
        clearTimeout(changeTimer);
        changeTimer = null;
      }
      await processBufferedChanges();
    } 
    // Otherwise, set a timer to process after a short delay
    else if (!changeTimer) {
      changeTimer = setTimeout(processBufferedChanges, 1000); // Process after 1 second of inactivity
    }
  }
}

// ---------- MAIN ----------
(async () => {
  try {
    await mongo.connect();
    console.log("Connected to MongoDB");

    // Ensure Pinecone index exists
    const existingIndexes = await pc.listIndexes();
    const indexNames = existingIndexes.indexes.map((idx) => idx.name);

    if (!indexNames.includes(PINECONE_INDEX)) {
      console.log(`Creating Pinecone index ${PINECONE_INDEX} (dim=${EMBEDDING_DIM})`);
      await pc.createIndex({
        name: PINECONE_INDEX,
        dimension: EMBEDDING_DIM,
        metric: "cosine",
        // Consider using pod-based indexing for large datasets
        spec: {
          serverless: {
            cloud: 'aws',
            region: 'us-east-1'
          }
        }
      });
      
      // Wait for index to be ready
      await new Promise(resolve => setTimeout(resolve, 10000));
    }

    if (process.argv.includes("--reindex")) {
      console.log("Starting full reindex...");
      await fullReindex();
      console.log("Reindex completed successfully");
      process.exit(0);
    } else {
      console.log("Starting change stream...");
      await runChangeStream();
    }
  } catch (error) {
    console.error("Fatal error:", error);
    process.exit(1);
  }
})();
