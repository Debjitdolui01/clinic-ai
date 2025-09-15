import Fastify from 'fastify';
import WebSocket from 'ws';
import dotenv from 'dotenv';
import fastifyFormBody from '@fastify/formbody';
import fastifyWs from '@fastify/websocket';
import { BedrockRuntimeClient, InvokeModelCommand } from "@aws-sdk/client-bedrock-runtime";
import { Pinecone } from "@pinecone-database/pinecone";
import twilio from 'twilio';

// Load environment variables from .env file
dotenv.config();

// Retrieve the OpenAI API key from environment variables.
const { OPENAI_API_KEY, EMBED_MODEL_ID, PINECONE_API_KEY, PINECONE_INDEX, AWS_REGION } = process.env;

//retrieve Twilio credentials from environment variables
const { TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_NUMBER, NGROK_URL } = process.env;
const twilioClient = twilio(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN);

if (!OPENAI_API_KEY) {
    console.error('Missing OpenAI API key. Please set it in the .env file.');
    process.exit(1);
}

// Check if Pinecone environment variables are set
if (!PINECONE_API_KEY || !PINECONE_INDEX) {
    console.error('Missing Pinecone environment variables. Please set PINECONE_API_KEY and PINECONE_INDEX in the .env file.');
    process.exit(1);
}

if (!EMBED_MODEL_ID) {
    console.error('Missing EMBED_MODEL_ID. Please set it in the .env file.');
    process.exit(1);
}

// ---------- CONFIG ----------
const bedrockClient = new BedrockRuntimeClient({ 
    region: AWS_REGION || "us-east-1" 
});
const pinecone = new Pinecone({ apiKey: PINECONE_API_KEY });
const index = pinecone.Index(PINECONE_INDEX);

// ---------- Titan Embeddings ----------
async function titanEmbed(text) {
    try {
        const body = { inputText: text };

        const command = new InvokeModelCommand({
            modelId: EMBED_MODEL_ID,
            contentType: "application/json",
            accept: "application/json",
            body: JSON.stringify(body),
        });

        const response = await bedrockClient.send(command);
        const result = JSON.parse(new TextDecoder().decode(response.body));

        // Titan may return "embedding" or "vector"
        const embedding = result.embedding || result.vector || [];
        if (!embedding || embedding.length === 0) {
            console.error('No embedding generated for text:', text);
            return [];
        }

        // Normalize vector
        const norm = Math.sqrt(embedding.reduce((sum, val) => sum + val * val, 0));
        return norm > 0 ? embedding.map((val) => val / norm) : embedding;
    } catch (error) {
        console.error('Error generating Titan embedding:', error.message);
        return [];
    }
}

// ---------- Pinecone Search ----------
async function searchPinecone(query, topK = 10, minScore = 0.05) {
    try {
        if (!query || query.trim().length === 0) {
            console.log("Empty query provided, skipping Pinecone search");
            return [];
        }

        console.log('Generating embedding for query:', query);
        const embedding = await titanEmbed(query);

        if (embedding.length === 0) {
            console.log('Embedding failed, no results');
            return [];
        }

        console.log('Querying Pinecone index with embedding:', PINECONE_INDEX);
        const res = await index.query({
            vector: embedding,
            topK,
            includeMetadata: true,
            includeValues: false,
        });

        let matches = (res.matches || []).filter((m) => (m.score || 0) >= minScore);
        matches.sort((a, b) => (b.score || 0) - (a.score || 0));

        console.log('Total matches:', matches.length, 'with score >=', minScore);
        return matches;
    } catch (error) {
        console.error('Error searching Pinecone:', error);
        return [];
    }
}


// ---------- Combined Search (Pinecone only) ----------
async function searchDatabase(query) {
  try {
    const results = await searchPinecone(query); // call your Pinecone search

    if (!results || results.length === 0) {
      return "NO_RELEVANT_INFORMATION";
    }

    return results
      .map(r =>
        r.metadata?.text_preview ||
        r.metadata?.text ||
        r.metadata?.content ||
        r.metadata?.answer ||
        JSON.stringify(r.metadata)
      )
      .join("\n\n");

  } catch (err) {
    console.error("Database error:", err);
    return "DATABASE_ERROR";
  }
}

// Initialize Fastify
const fastify = Fastify();
fastify.register(fastifyFormBody);
fastify.register(fastifyWs);

// Constants
const VOICE = 'alloy';
const TEMPERATURE = 0.3;
const PORT = process.env.PORT;

// List of Event Types to log to the console
const LOG_EVENT_TYPES = [
    'error',
    'response.content.done',
    'rate_limits.updated',
    'response.done',
    'input_audio_buffer.committed',
    'input_audio_buffer.speech_stopped',
    'input_audio_buffer.speech_started',
    'session.created',
    'session.updated',
    'conversation.item.input_audio_transcription.completed'
];

// Show AI response elapsed timing calculations
const SHOW_TIMING_MATH = false;

// Root Route
fastify.get('/', async (request, reply) => {
    reply.send({ message: 'Twilio Media Stream Server with Pinecone Integration is running!' });
});

// Make call route
fastify.post('/make_call', async (request, reply) => {
  const { to } = request.body;
  if (!to) return reply.code(400).send({ error: "Missing 'to' number" });

  try {
    const call = await twilioClient.calls.create({
      from: TWILIO_NUMBER,
      to: to,
      url: `${NGROK_URL}/incoming-call`, // must be public and reachable
    });
    return reply.send(call);
  } catch (error) {
    console.error("Error making call:", error);
    return reply.code(500).send({ error: error.message });
  }
});

// Route for Twilio to handle incoming calls
fastify.all('/incoming-call', async (request, reply) => {
    const twimlResponse = `<?xml version="1.0" encoding="UTF-8"?>
                          <Response>
                              <Say voice="Google.en-US-Chirp3-HD-Aoede">Please wait while we connect your call to the A. I. voice assistant, powered by Debjit Dolui</Say>
                              <Pause length="1"/>
                              <Say voice="Google.en-US-Chirp3-HD-Aoede">O.K. you can start talking!</Say>
                              <Connect>
                                  <Stream url="wss://${request.headers.host}/media-stream" />
                              </Connect>
                          </Response>`;

    reply.type('text/xml').send(twimlResponse);
});

// WebSocket route for media-stream
fastify.register(async (fastify) => {
    fastify.get('/media-stream', { websocket: true }, (connection, req) => {
        console.log('Client connected');

        // Connection-specific state
        let streamSid = null;
        let latestMediaTimestamp = 0;
        let lastAssistantItem = null;
        let markQueue = [];
        let responseStartTimestampTwilio = null;
        let userInputBuffer = '';
        let isProcessingQuestion = false;

        const openAiWs = new WebSocket(`wss://api.openai.com/v1/realtime?model=gpt-4o-mini-realtime-preview-2024-12-17&temperature=${TEMPERATURE}`, {
            headers: {
                Authorization: `Bearer ${OPENAI_API_KEY}`,
            }
        });
        
        // Control initial session with OpenAI
        const initializeSession = async () => {
    
        const testResult = await searchDatabase("This is the hospital knowledge base. Ask a question to continue.");
      

    const sessionUpdate = {
        type: 'session.update',
        session: {
            type: 'realtime',
            model: "gpt-4o-mini-realtime-preview-2024-12-17",
            output_modalities: ["audio"],
            audio: {
                input: { format: { type: 'audio/pcmu' }, turn_detection: { type: "server_vad" } },
                output: { format: { type: 'audio/pcmu' }, voice: VOICE },
            },
            instructions: `You are a helpful AI assistant. You MUST answer questions based ONLY on this database information: ${testResult}. If the answer is not in this database, say "I don't have that information." Never make up information.`,
        },
    };

    console.log('Sending session update');
    openAiWs.send(JSON.stringify(sessionUpdate));
};


     // Process user question with database lookup
        const processUserQuestion = async (questionText) => {
            if (isProcessingQuestion) return;
            
            isProcessingQuestion = true;
            console.log('Processing question:', questionText);
            
            try {
                // Query the database
                const dbContext = await searchDatabase(questionText);
                
                // Create a conversation item with the database context
                const conversationItem = {
                    type: 'conversation.item.create',
                    item: {
                        type: 'message',
                        role: 'user',
                        content: [
                            {
                                type: 'input_text',
                                text: `User question: ${questionText}\n\n${dbContext}\n\nAnswer the user's question based ONLY on the database information above. If the information is not in the database, say "Sorry, I don't have that information."`
                            }
                        ]
                    }
                };
                
                console.log('Sending conversation item with database context');
                openAiWs.send(JSON.stringify(conversationItem));
                openAiWs.send(JSON.stringify({ type: 'response.create' }));
                
            } catch (error) {
                console.error('Error processing user question:', error);
            } finally {
                setTimeout(() => {
                    isProcessingQuestion = false;
                    userInputBuffer = ''; // Clear the buffer after processing
                }, 1000);
            }
        };

        // ... rest of the WebSocket handling code remains the same ...
        // Handle interruption when the caller's speech starts
        const handleSpeechStartedEvent = () => {
            if (markQueue.length > 0 && responseStartTimestampTwilio != null) {
                const elapsedTime = latestMediaTimestamp - responseStartTimestampTwilio;
                if (SHOW_TIMING_MATH) console.log(`Calculating elapsed time for truncation: ${latestMediaTimestamp} - ${responseStartTimestampTwilio} = ${elapsedTime}ms`);

                if (lastAssistantItem) {
                    const truncateEvent = {
                        type: 'conversation.item.truncate',
                        item_id: lastAssistantItem,
                        content_index: 0,
                        audio_end_ms: elapsedTime
                    };
                    if (SHOW_TIMING_MATH) console.log('Sending truncation event:', JSON.stringify(truncateEvent));
                    openAiWs.send(JSON.stringify(truncateEvent));
                }

                connection.send(JSON.stringify({
                    event: 'clear',
                    streamSid: streamSid
                }));

                // Reset
                markQueue = [];
                lastAssistantItem = null;
                responseStartTimestampTwilio = null;
            }
        };

        // Send mark messages to Media Streams
        const sendMark = (connection, streamSid) => {
            if (streamSid) {
                const markEvent = {
                    event: 'mark',
                    streamSid: streamSid,
                    mark: { name: 'responsePart' }
                };
                connection.send(JSON.stringify(markEvent));
                markQueue.push('responsePart');
            }
        };

        // Open event for OpenAI WebSocket
        openAiWs.on('open', () => {
            console.log('Connected to the OpenAI Realtime API');
            setTimeout(initializeSession, 100);
        });

        // Listen for messages from the OpenAI WebSocket
        openAiWs.on('message', (data) => {
            try {
                const response = JSON.parse(data);

                // Log more events for debugging
                if (LOG_EVENT_TYPES.includes(response.type) || response.type.includes('transcription')) {
                    console.log(`Received event: ${response.type}`, JSON.stringify(response).substring(0, 200));
                }

                if (response.type === 'response.output_audio.delta' && response.delta) {
                    const audioDelta = {
                        event: 'media',
                        streamSid: streamSid,
                        media: { payload: response.delta }
                    };
                    connection.send(JSON.stringify(audioDelta));

                    if (!responseStartTimestampTwilio) {
                        responseStartTimestampTwilio = latestMediaTimestamp;
                        if (SHOW_TIMING_MATH) console.log(`Setting start timestamp for new response: ${responseStartTimestampTwilio}ms`);
                    }

                    if (response.item_id) {
                        lastAssistantItem = response.item_id;
                    }
                    
                    sendMark(connection, streamSid);
                }

                if (response.type === 'input_audio_buffer.speech_started') {
                    handleSpeechStartedEvent();
                }
                
                // Capture transcribed text to process questions
                if (response.type === 'conversation.item.input_audio_transcription.completed' && 
                    response.transcription && !isProcessingQuestion) {
                    const transcribedText = response.transcription.text;
                    console.log('Transcribed text:', transcribedText);
                    userInputBuffer += transcribedText + ' ';
                    
                    // Process question when user stops speaking
                    if (transcribedText.endsWith('?') || transcribedText.endsWith('.') || 
                        transcribedText.length > 20) {
                        console.log('Processing user question:', userInputBuffer.trim());
                        processUserQuestion(userInputBuffer.trim());
                    }
                }

            } catch (error) {
                console.error('Error processing OpenAI message:', error, 'Raw message:', data);
            }
        });

        // Handle incoming messages from Twilio
        connection.on('message', async (message) => {
            try {
                const data = JSON.parse(message.toString());

                switch (data.event) {
                    case 'media':
                        latestMediaTimestamp = data.media.timestamp;
                        if (openAiWs.readyState === WebSocket.OPEN) {
                            const audioAppend = {
                                type: 'input_audio_buffer.append',
                                audio: data.media.payload
                            };
                            openAiWs.send(JSON.stringify(audioAppend));
                        }
                        break;
                    case 'start':
                        streamSid = data.start.streamSid;
                        console.log('Incoming stream has started', streamSid);
                        responseStartTimestampTwilio = null; 
                        latestMediaTimestamp = 0;
                        userInputBuffer = '';
                        isProcessingQuestion = false;
                        break;
                    case 'mark':
                        if (markQueue.length > 0) {
                            markQueue.shift();
                        }
                        break;
                    default:
                        console.log('Received non-media event:', data.event);
                        break;
                }
            } catch (error) {
                console.error('Error parsing message:', error, 'Message:', message);
            }
        });

        // Handle connection close
        connection.on('close', () => {
            if (openAiWs.readyState === WebSocket.OPEN) openAiWs.close();
            console.log('Client disconnected.');
        });

        // Handle WebSocket close and errors
        openAiWs.on('close', () => {
            console.log('Disconnected from the OpenAI Realtime API');
        });

        openAiWs.on('error', (error) => {
            console.error('Error in the OpenAI WebSocket:', error);
        });
    });
});

fastify.listen({ port: PORT }, (err) => {
    if (err) {
        console.error(err);
        process.exit(1);
    }
    console.log(`Server is listening on port ${PORT}`);
});