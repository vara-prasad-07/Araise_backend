import os
import cv2
import base64
import numpy as np
import logging
import uuid
import asyncio
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from excersises import PoseDetector, BicepCurl, Squat, Pushup, Plank

logging.basicConfig(level=logging.INFO)

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class OptimizedConnectionManager:
    def __init__(self, max_workers=4):
        # Store active connections and their exercise instances
        self.active_connections: Dict[str, Dict[str, Any]] = {}
        # Shared pose detector for all connections (thread-safe)
        self.detector = PoseDetector()
        # Thread pool for CPU-intensive operations
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        # Frame processing queue to prevent backlog
        self.processing_queues: Dict[str, asyncio.Queue] = {}
    
    def connect(self, websocket: WebSocket, exercise: str) -> str:
        """Create a new connection with unique exercise instances"""
        connection_id = str(uuid.uuid4())
        
        # Create exercise instances specific to this connection
        exercise_instances = {
            "biceps": BicepCurl(self.detector),
            "squats": Squat(self.detector), 
            "pushups": Pushup(self.detector),
            "plank": Plank(self.detector)
        }
        
        self.active_connections[connection_id] = {
            "websocket": websocket,
            "exercise": exercise,
            "exercise_instances": exercise_instances,
            "current_instance": exercise_instances.get(exercise),
            "last_frame_time": 0  # For frame rate control
        }
        
        # Create processing queue for this connection
        self.processing_queues[connection_id] = asyncio.Queue(maxsize=2)  # Limit queue size
        
        logging.info(f"New connection {connection_id} for exercise: {exercise}")
        return connection_id
    
    def disconnect(self, connection_id: str):
        """Remove connection and clean up resources"""
        if connection_id in self.active_connections:
            exercise = self.active_connections[connection_id]["exercise"]
            del self.active_connections[connection_id]
            
            # Clean up processing queue
            if connection_id in self.processing_queues:
                del self.processing_queues[connection_id]
            
            logging.info(f"Connection {connection_id} disconnected from exercise: {exercise}")
    
    def get_connection(self, connection_id: str) -> Dict[str, Any]:
        """Get connection data"""
        return self.active_connections.get(connection_id)
    
    def get_stats(self) -> Dict[str, int]:
        """Get connection statistics"""
        stats = {"total": len(self.active_connections)}
        for conn_data in self.active_connections.values():
            exercise = conn_data["exercise"]
            stats[exercise] = stats.get(exercise, 0) + 1
        return stats
    
    def process_frame_sync(self, frame, exercise_instance):
        """Synchronous frame processing for thread pool"""
        try:
            return exercise_instance.process(frame)
        except Exception as e:
            logging.error(f"Frame processing error: {e}")
            return None, 0, "Processing error", 0, "error"

# Global connection manager
manager = OptimizedConnectionManager()

@app.get("/")
async def root():
    return {"message": "Optimized Server running"}

@app.get("/stats")
async def get_stats():
    """Get current connection statistics"""
    return manager.get_stats()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "active_connections": len(manager.active_connections),
        "executor_workers": manager.executor._max_workers
    }

async def frame_rate_limiter(connection_id: str, target_fps: int = 15):
    """Limit frame processing rate to prevent overload"""
    import time
    connection_data = manager.get_connection(connection_id)
    if not connection_data:
        return False
    
    current_time = time.time()
    last_frame_time = connection_data.get("last_frame_time", 0)
    frame_interval = 1.0 / target_fps
    
    if current_time - last_frame_time < frame_interval:
        return False  # Skip this frame
    
    connection_data["last_frame_time"] = current_time
    return True

@app.websocket("/ws/{exercise}")
async def websocket_endpoint(websocket: WebSocket, exercise: str):
    await websocket.accept()
    
    # Create a unique connection with dedicated exercise instances
    connection_id = manager.connect(websocket, exercise)
    connection_data = manager.get_connection(connection_id)
    
    if not connection_data:
        await websocket.close(code=1003)
        return
    
    current_exercise_instance = connection_data["current_instance"]
    
    if not current_exercise_instance:
        await websocket.send_json({"error": f"Exercise '{exercise}' not supported"})
        await websocket.close(code=1003)
        return

    try:
        while True:
            data = await websocket.receive_text()
            if not data:
                continue

            # Frame rate limiting to prevent overload
            if not await frame_rate_limiter(connection_id):
                continue

            try:
                # Decode image
                if data.startswith("data:image"):
                    data = data.split(",")[1]

                img_data = base64.b64decode(data)
                nparr = np.frombuffer(img_data, np.uint8)
                if nparr.size == 0:
                    continue

                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                
                # Resize frame for faster processing
                height, width = frame.shape[:2]
                if width > 640:  # Resize large frames
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                    
            except Exception as e:
                logging.error(f"Image decode error for connection {connection_id}: {e}")
                continue

            try:
                # Check if queue is full (skip frame if backed up)
                processing_queue = manager.processing_queues.get(connection_id)
                if processing_queue and processing_queue.qsize() >= processing_queue.maxsize:
                    continue  # Skip this frame to prevent backlog

                # Process frame in thread pool for better performance
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    manager.executor, 
                    manager.process_frame_sync, 
                    frame, 
                    current_exercise_instance
                )
                
                processed_frame, reps, feedback, angle, stage = result
                
                if processed_frame is None:
                    continue

                # Encode with optimized quality for faster transmission
                encode_param = [cv2.IMWRITE_JPEG_QUALITY, 60]  # Lower quality for speed
                _, buffer = cv2.imencode(".jpg", processed_frame, encode_param)
                processed_frame_b64 = base64.b64encode(buffer).decode("utf-8")

                response = {
                    "exercise": exercise,
                    "reps": reps,
                    "feedback": feedback,
                    "angle": angle,
                    "stage": stage,
                    "processed_frame": processed_frame_b64,
                    "connection_id": connection_id[:8]  # Short ID for debugging
                }

                await websocket.send_json(response)
                
            except Exception as e:
                logging.error(f"Processing error for connection {connection_id}: {e}")
                continue

    except WebSocketDisconnect:
        logging.info(f"WebSocket disconnected: {connection_id}")
    except Exception as e:
        logging.error(f"WebSocket error for connection {connection_id}: {e}")
    finally:
        # Always clean up the connection
        manager.disconnect(connection_id)

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown"""
    manager.executor.shutdown(wait=True)
    logging.info("Server shutdown complete")
