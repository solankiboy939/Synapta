"""
Production FastAPI Application for DeepSHM
Enterprise-grade REST API with authentication, rate limiting,
monitoring, and comprehensive error handling
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Security, BackgroundTasks, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST
import jwt
from pydantic import BaseModel, Field, validator
import pandas as pd

from ..core.database import get_database_manager, DatabaseManager
from ..services.anomaly_service import AnomalyDetectionService
from ..services.damage_service import DamageLocalizationService
from ..services.prognostics_service import PrognosticsService
from ..services.notification_service import NotificationService
from ..config.config_manager import get_config_manager
from ..utils.security import verify_jwt_token, RateLimiter
from ..utils.monitoring import setup_logging, MetricsCollector

# Metrics
REQUEST_COUNT = Counter('deepshm_requests_total', 'Total requests', ['method', 'endpoint', 'status'])
REQUEST_DURATION = Histogram('deepshm_request_duration_seconds', 'Request duration')
ACTIVE_CONNECTIONS = Gauge('deepshm_active_connections', 'Active connections')
ANOMALIES_DETECTED = Counter('deepshm_anomalies_total', 'Total anomalies detected', ['aircraft_type', 'severity'])

logger = logging.getLogger(__name__)


# Pydantic Models
class AircraftInfo(BaseModel):
    tail_number: str = Field(..., regex=r'^[A-Z0-9-]{3,10}$')
    aircraft_type: str = Field(..., min_length=3, max_length=50)
    manufacturer: str = Field(default="Airbus")


class SensorDataPoint(BaseModel):
    sensor_id: str = Field(..., min_length=1, max_length=50)
    timestamp: datetime
    value: float = Field(..., ge=-1000, le=1000)
    quality: Optional[str] = Field(default="good")


class SensorBatch(BaseModel):
    aircraft_id: int = Field(..., gt=0)
    flight_id: Optional[str] = None
    data_points: List[SensorDataPoint] = Field(..., min_items=1, max_items=1000)
    
    @validator('data_points')
    def validate_timestamps(cls, v):
        # Ensure timestamps are within reasonable range
        now = datetime.utcnow()
        for point in v:
            if point.timestamp > now + timedelta(minutes=5):
                raise ValueError("Future timestamps not allowed")
            if point.timestamp < now - timedelta(days=7):
                raise ValueError("Timestamps older than 7 days not allowed")
        return v


class AnomalyResponse(BaseModel):
    anomaly_id: int
    aircraft_id: int
    detection_timestamp: datetime
    anomaly_type: str
    confidence_score: float
    severity: str
    affected_sensors: List[str]
    recommended_actions: List[str]


class MaintenanceAlert(BaseModel):
    alert_id: int
    aircraft_id: int
    alert_type: str
    priority: str
    estimated_rul: Optional[float]
    rul_uncertainty: Optional[float]
    recommended_action: str
    created_at: datetime


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, bool]
    version: str


# Application Lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Startup
    logger.info("Starting DeepSHM Production API")
    
    # Initialize services
    app.state.db_manager = await get_database_manager()
    app.state.anomaly_service = AnomalyDetectionService()
    app.state.damage_service = DamageLocalizationService()
    app.state.prognostics_service = PrognosticsService()
    app.state.notification_service = NotificationService()
    app.state.metrics_collector = MetricsCollector()
    app.state.rate_limiter = RateLimiter()
    
    # Load ML models
    await app.state.anomaly_service.load_model()
    await app.state.damage_service.load_model()
    await app.state.prognostics_service.load_model()
    
    logger.info("DeepSHM API started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down DeepSHM API")
    await app.state.db_manager.close()


# Create FastAPI app
app = FastAPI(
    title="DeepSHM Production API",
    description="Enterprise Structural Health Monitoring System for Airbus Aircraft",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan
)

# Security
security = HTTPBearer()

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://maintenance.airbus.com", "https://ops.airbus.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["maintenance.airbus.com", "ops.airbus.com", "localhost"]
)


# Dependency Functions
async def get_current_user(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify JWT token and get current user"""
    try:
        payload = verify_jwt_token(credentials.credentials)
        return payload
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid authentication token")


async def check_rate_limit(request: Request):
    """Check rate limiting"""
    client_ip = request.client.host
    if not app.state.rate_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


# Middleware for metrics
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Collect metrics for all requests"""
    start_time = datetime.utcnow()
    
    response = await call_next(request)
    
    # Record metrics
    duration = (datetime.utcnow() - start_time).total_seconds()
    REQUEST_DURATION.observe(duration)
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    return response


# Health Check Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """System health check"""
    db_health = await app.state.db_manager.health_check()
    
    all_healthy = all(db_health.values())
    
    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        timestamp=datetime.utcnow(),
        services=db_health,
        version="1.0.0"
    )


@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Aircraft Management
@app.post("/api/v1/aircraft", dependencies=[Depends(get_current_user), Depends(check_rate_limit)])
async def register_aircraft(aircraft: AircraftInfo):
    """Register new aircraft in the system"""
    try:
        # Check if aircraft already exists
        existing = await app.state.db_manager.get_aircraft_by_tail_number(aircraft.tail_number)
        if existing:
            raise HTTPException(status_code=409, detail="Aircraft already registered")
        
        # Register aircraft
        aircraft_data = {
            "tail_number": aircraft.tail_number,
            "aircraft_type": aircraft.aircraft_type,
            "manufacturer": aircraft.manufacturer,
            "status": "active"
        }
        
        async with app.state.db_manager.get_session() as session:
            from ..core.database import AircraftModel
            new_aircraft = AircraftModel(**aircraft_data)
            session.add(new_aircraft)
            await session.flush()
            aircraft_id = new_aircraft.id
        
        logger.info(f"Aircraft {aircraft.tail_number} registered with ID {aircraft_id}")
        return {"aircraft_id": aircraft_id, "status": "registered"}
        
    except Exception as e:
        logger.error(f"Failed to register aircraft: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/v1/aircraft/{tail_number}")
async def get_aircraft(tail_number: str, user=Depends(get_current_user)):
    """Get aircraft information"""
    aircraft = await app.state.db_manager.get_aircraft_by_tail_number(tail_number)
    if not aircraft:
        raise HTTPException(status_code=404, detail="Aircraft not found")
    return aircraft


# Sensor Data Ingestion
@app.post("/api/v1/sensor-data", dependencies=[Depends(get_current_user), Depends(check_rate_limit)])
async def ingest_sensor_data(sensor_batch: SensorBatch, background_tasks: BackgroundTasks):
    """Ingest real-time sensor data"""
    try:
        # Store sensor data
        sensor_data = {
            point.sensor_id: point.value 
            for point in sensor_batch.data_points
        }
        
        await app.state.db_manager.store_sensor_data(
            sensor_batch.aircraft_id, 
            sensor_data
        )
        
        # Trigger anomaly detection in background
        background_tasks.add_task(
            process_sensor_data_async,
            sensor_batch.aircraft_id,
            sensor_data,
            sensor_batch.flight_id
        )
        
        return {"status": "accepted", "data_points": len(sensor_batch.data_points)}
        
    except Exception as e:
        logger.error(f"Failed to ingest sensor data: {e}")
        raise HTTPException(status_code=500, detail="Failed to process sensor data")


async def process_sensor_data_async(aircraft_id: int, sensor_data: Dict, flight_id: Optional[str]):
    """Process sensor data asynchronously"""
    try:
        # Run anomaly detection
        anomaly_result = await app.state.anomaly_service.detect_anomalies(
            aircraft_id, sensor_data
        )
        
        if anomaly_result.is_anomaly:
            # Store anomaly
            anomaly_data = {
                "aircraft_id": aircraft_id,
                "flight_id": flight_id,
                "detection_timestamp": datetime.utcnow(),
                "anomaly_type": anomaly_result.anomaly_type,
                "confidence_score": anomaly_result.confidence,
                "severity": anomaly_result.severity,
                "affected_sensors": anomaly_result.affected_sensors,
                "model_version": anomaly_result.model_version
            }
            
            anomaly_id = await app.state.db_manager.store_anomaly(anomaly_data)
            
            # Update metrics
            ANOMALIES_DETECTED.labels(
                aircraft_type="A350",  # Get from aircraft data
                severity=anomaly_result.severity
            ).inc()
            
            # Send notifications for critical anomalies
            if anomaly_result.severity in ["critical", "high"]:
                await app.state.notification_service.send_alert(anomaly_data)
            
            logger.info(f"Anomaly detected: ID {anomaly_id}, Type: {anomaly_result.anomaly_type}")
        
    except Exception as e:
        logger.error(f"Failed to process sensor data async: {e}")


# Anomaly Detection
@app.get("/api/v1/aircraft/{aircraft_id}/anomalies", response_model=List[AnomalyResponse])
async def get_anomalies(
    aircraft_id: int,
    limit: int = 50,
    status: Optional[str] = None,
    user=Depends(get_current_user)
):
    """Get anomalies for aircraft"""
    try:
        anomalies = await app.state.db_manager.get_active_anomalies(aircraft_id)
        
        # Convert to response format
        response_anomalies = []
        for anomaly in anomalies[:limit]:
            response_anomalies.append(AnomalyResponse(
                anomaly_id=anomaly["id"],
                aircraft_id=anomaly["aircraft_id"],
                detection_timestamp=anomaly["detection_timestamp"],
                anomaly_type=anomaly["anomaly_type"],
                confidence_score=anomaly["confidence_score"],
                severity=anomaly["severity"],
                affected_sensors=anomaly["affected_sensors"] or [],
                recommended_actions=get_recommended_actions(anomaly["anomaly_type"])
            ))
        
        return response_anomalies
        
    except Exception as e:
        logger.error(f"Failed to get anomalies: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve anomalies")


# Prognostics
@app.get("/api/v1/aircraft/{aircraft_id}/rul")
async def get_rul_prediction(aircraft_id: int, user=Depends(get_current_user)):
    """Get Remaining Useful Life prediction"""
    try:
        # Get recent sensor data
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=24)
        
        sensor_history = await app.state.db_manager.get_sensor_history(
            aircraft_id, 
            ["sensor_1", "sensor_2", "sensor_3", "sensor_4"],
            start_time,
            end_time
        )
        
        if sensor_history.empty:
            raise HTTPException(status_code=404, detail="No sensor data available")
        
        # Run prognostics
        rul_result = await app.state.prognostics_service.predict_rul(sensor_history)
        
        return {
            "aircraft_id": aircraft_id,
            "estimated_rul_cycles": rul_result.rul_cycles,
            "uncertainty_lower": rul_result.uncertainty_lower,
            "uncertainty_upper": rul_result.uncertainty_upper,
            "confidence": rul_result.confidence,
            "prediction_timestamp": datetime.utcnow(),
            "model_version": rul_result.model_version
        }
        
    except Exception as e:
        logger.error(f"Failed to get RUL prediction: {e}")
        raise HTTPException(status_code=500, detail="Failed to predict RUL")


# Maintenance Integration
@app.post("/api/v1/maintenance/alerts")
async def create_maintenance_alert(
    aircraft_id: int,
    alert_type: str,
    priority: str,
    description: str,
    user=Depends(get_current_user)
):
    """Create maintenance alert"""
    try:
        alert_data = {
            "aircraft_id": aircraft_id,
            "alert_type": alert_type,
            "priority": priority,
            "recommended_action": description,
            "status": "open"
        }
        
        alert_id = await app.state.db_manager.create_maintenance_alert(alert_data)
        
        # Integrate with SAP if configured
        if app.state.config.get("maintenance.sap_integration.enabled"):
            await create_sap_work_order(alert_data)
        
        return {"alert_id": alert_id, "status": "created"}
        
    except Exception as e:
        logger.error(f"Failed to create maintenance alert: {e}")
        raise HTTPException(status_code=500, detail="Failed to create alert")


# Utility Functions
def get_recommended_actions(anomaly_type: str) -> List[str]:
    """Get recommended actions for anomaly type"""
    actions_map = {
        "impact_damage": [
            "Schedule detailed inspection",
            "Perform ultrasonic C-scan",
            "Check surrounding structure"
        ],
        "crack_propagation": [
            "Immediate inspection required",
            "Monitor crack growth rate",
            "Consider repair or replacement"
        ],
        "delamination": [
            "Thermographic inspection",
            "Assess structural integrity",
            "Plan composite repair"
        ],
        "sensor_drift": [
            "Calibrate affected sensors",
            "Check sensor mounting",
            "Replace if necessary"
        ]
    }
    return actions_map.get(anomaly_type, ["Contact maintenance team"])


async def create_sap_work_order(alert_data: Dict):
    """Create work order in SAP system"""
    # Implementation for SAP integration
    pass


# Error Handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.utcnow().isoformat(),
            "path": request.url.path
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "timestamp": datetime.utcnow().isoformat(),
            "path": request.url.path
        }
    )


if __name__ == "__main__":
    # Production server configuration
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        workers=4,
        log_level="info",
        access_log=True,
        reload=False
    )