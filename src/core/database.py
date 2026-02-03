"""
Production Database Layer for DeepSHM
Enterprise-grade database connectivity with connection pooling, 
failover, and transaction management
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
import asyncpg
import aioredis
from influxdb_client.client.influxdb_client_async import InfluxDBClientAsync
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, Text, JSON
import pandas as pd
from dataclasses import dataclass

from ..config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

Base = declarative_base()


@dataclass
class DatabaseConfig:
    """Database configuration dataclass"""
    host: str
    port: int
    database: str
    username: str
    password: str
    ssl_mode: str = "require"
    connection_pool_size: int = 20
    max_overflow: int = 30


class AircraftModel(Base):
    """Aircraft database model"""
    __tablename__ = "aircraft"
    
    id = Column(Integer, primary_key=True)
    tail_number = Column(String(20), unique=True, nullable=False)
    aircraft_type = Column(String(50), nullable=False)
    manufacturer = Column(String(50), nullable=False)
    manufacturing_date = Column(DateTime)
    total_flight_hours = Column(Float, default=0.0)
    total_cycles = Column(Integer, default=0)
    status = Column(String(20), default="active")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class SensorModel(Base):
    """Sensor configuration model"""
    __tablename__ = "sensors"
    
    id = Column(Integer, primary_key=True)
    aircraft_id = Column(Integer, nullable=False)
    sensor_id = Column(String(50), nullable=False)
    sensor_type = Column(String(50), nullable=False)  # FBG, AE, strain, temp
    location_x = Column(Float)
    location_y = Column(Float)
    location_z = Column(Float)
    calibration_date = Column(DateTime)
    status = Column(String(20), default="active")
    metadata = Column(JSON)


class AnomalyModel(Base):
    """Anomaly detection results model"""
    __tablename__ = "anomalies"
    
    id = Column(Integer, primary_key=True)
    aircraft_id = Column(Integer, nullable=False)
    flight_id = Column(String(50))
    detection_timestamp = Column(DateTime, nullable=False)
    anomaly_type = Column(String(50), nullable=False)
    confidence_score = Column(Float, nullable=False)
    severity = Column(String(20), nullable=False)
    affected_sensors = Column(JSON)
    raw_data_path = Column(String(500))
    model_version = Column(String(20))
    status = Column(String(20), default="open")
    investigated_by = Column(String(100))
    resolution_notes = Column(Text)


class MaintenanceAlertModel(Base):
    """Maintenance alert model"""
    __tablename__ = "maintenance_alerts"
    
    id = Column(Integer, primary_key=True)
    aircraft_id = Column(Integer, nullable=False)
    alert_type = Column(String(50), nullable=False)
    priority = Column(String(20), nullable=False)
    estimated_rul = Column(Float)
    rul_uncertainty = Column(Float)
    recommended_action = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    scheduled_maintenance = Column(DateTime)
    work_order_id = Column(String(50))
    status = Column(String(20), default="open")


class DatabaseManager:
    """
    Production database manager with connection pooling,
    failover, and transaction management
    """
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.pg_engine = None
        self.session_factory = None
        self.redis_client = None
        self.influx_client = None
        self._initialized = False
        
    async def initialize(self):
        """Initialize all database connections"""
        try:
            await self._init_postgresql()
            await self._init_redis()
            await self._init_influxdb()
            self._initialized = True
            logger.info("Database connections initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize database connections: {e}")
            raise
    
    async def _init_postgresql(self):
        """Initialize PostgreSQL connection with pooling"""
        db_config = self.config.get_database_config()
        
        connection_string = (
            f"postgresql+asyncpg://{db_config.username}:{db_config.password}"
            f"@{db_config.host}:{db_config.port}/{db_config.database}"
        )
        
        self.pg_engine = create_async_engine(
            connection_string,
            pool_size=db_config.connection_pool_size,
            max_overflow=db_config.max_overflow,
            pool_pre_ping=True,
            pool_recycle=3600,
            echo=False
        )
        
        self.session_factory = async_sessionmaker(
            self.pg_engine,
            class_=AsyncSession,
            expire_on_commit=False
        )
        
        # Create tables if they don't exist
        async with self.pg_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    
    async def _init_redis(self):
        """Initialize Redis connection for caching"""
        redis_config = self.config.get_redis_config()
        
        self.redis_client = await aioredis.from_url(
            f"redis://{redis_config['host']}:{redis_config['port']}",
            password=redis_config.get('password'),
            db=redis_config.get('db', 0),
            max_connections=redis_config.get('max_connections', 50),
            retry_on_timeout=True
        )
    
    async def _init_influxdb(self):
        """Initialize InfluxDB for time-series data"""
        influx_config = self.config.get_influx_config()
        
        self.influx_client = InfluxDBClientAsync(
            url=f"http://{influx_config['host']}:{influx_config['port']}",
            token=influx_config.get('token'),
            org=influx_config.get('org', 'airbus'),
            timeout=30000
        )
    
    @asynccontextmanager
    async def get_session(self):
        """Get database session with automatic cleanup"""
        if not self._initialized:
            await self.initialize()
            
        async with self.session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()
    
    async def get_aircraft_by_tail_number(self, tail_number: str) -> Optional[Dict]:
        """Get aircraft information by tail number"""
        async with self.get_session() as session:
            result = await session.execute(
                "SELECT * FROM aircraft WHERE tail_number = :tail_number",
                {"tail_number": tail_number}
            )
            row = result.fetchone()
            return dict(row) if row else None
    
    async def store_sensor_data(self, aircraft_id: int, sensor_data: Dict[str, Any]):
        """Store real-time sensor data in InfluxDB"""
        try:
            from influxdb_client import Point
            
            points = []
            timestamp = datetime.utcnow()
            
            for sensor_id, value in sensor_data.items():
                point = (
                    Point("sensor_readings")
                    .tag("aircraft_id", str(aircraft_id))
                    .tag("sensor_id", sensor_id)
                    .field("value", float(value))
                    .time(timestamp)
                )
                points.append(point)
            
            write_api = self.influx_client.write_api()
            await write_api.write(
                bucket="sensor_data",
                record=points
            )
            
        except Exception as e:
            logger.error(f"Failed to store sensor data: {e}")
            raise
    
    async def get_sensor_history(
        self, 
        aircraft_id: int, 
        sensor_ids: List[str],
        start_time: datetime,
        end_time: datetime
    ) -> pd.DataFrame:
        """Retrieve sensor data history"""
        try:
            query = f'''
            from(bucket: "sensor_data")
                |> range(start: {start_time.isoformat()}, stop: {end_time.isoformat()})
                |> filter(fn: (r) => r._measurement == "sensor_readings")
                |> filter(fn: (r) => r.aircraft_id == "{aircraft_id}")
                |> filter(fn: (r) => contains(value: r.sensor_id, set: {sensor_ids}))
                |> pivot(rowKey:["_time"], columnKey: ["sensor_id"], valueColumn: "_value")
            '''
            
            query_api = self.influx_client.query_api()
            result = await query_api.query_data_frame(query)
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to retrieve sensor history: {e}")
            raise
    
    async def store_anomaly(self, anomaly_data: Dict[str, Any]) -> int:
        """Store anomaly detection result"""
        async with self.get_session() as session:
            anomaly = AnomalyModel(**anomaly_data)
            session.add(anomaly)
            await session.flush()
            return anomaly.id
    
    async def get_active_anomalies(self, aircraft_id: int) -> List[Dict]:
        """Get active anomalies for aircraft"""
        async with self.get_session() as session:
            result = await session.execute(
                """
                SELECT * FROM anomalies 
                WHERE aircraft_id = :aircraft_id AND status = 'open'
                ORDER BY detection_timestamp DESC
                """,
                {"aircraft_id": aircraft_id}
            )
            return [dict(row) for row in result.fetchall()]
    
    async def create_maintenance_alert(self, alert_data: Dict[str, Any]) -> int:
        """Create maintenance alert"""
        async with self.get_session() as session:
            alert = MaintenanceAlertModel(**alert_data)
            session.add(alert)
            await session.flush()
            return alert.id
    
    async def cache_set(self, key: str, value: Any, ttl: int = 3600):
        """Set cache value with TTL"""
        try:
            import json
            serialized_value = json.dumps(value, default=str)
            await self.redis_client.setex(key, ttl, serialized_value)
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
    
    async def cache_get(self, key: str) -> Optional[Any]:
        """Get cache value"""
        try:
            import json
            value = await self.redis_client.get(key)
            return json.loads(value) if value else None
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            return None
    
    async def health_check(self) -> Dict[str, bool]:
        """Check health of all database connections"""
        health = {
            "postgresql": False,
            "redis": False,
            "influxdb": False
        }
        
        try:
            # PostgreSQL health check
            async with self.get_session() as session:
                await session.execute("SELECT 1")
                health["postgresql"] = True
        except Exception as e:
            logger.error(f"PostgreSQL health check failed: {e}")
        
        try:
            # Redis health check
            await self.redis_client.ping()
            health["redis"] = True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
        
        try:
            # InfluxDB health check
            health_api = self.influx_client.health()
            health_status = await health_api.check()
            health["influxdb"] = health_status.status == "pass"
        except Exception as e:
            logger.error(f"InfluxDB health check failed: {e}")
        
        return health
    
    async def close(self):
        """Close all database connections"""
        if self.pg_engine:
            await self.pg_engine.dispose()
        
        if self.redis_client:
            await self.redis_client.close()
        
        if self.influx_client:
            await self.influx_client.close()
        
        logger.info("Database connections closed")


# Singleton instance
_db_manager = None

async def get_database_manager() -> DatabaseManager:
    """Get singleton database manager instance"""
    global _db_manager
    if _db_manager is None:
        from ..config.config_manager import get_config_manager
        config = get_config_manager()
        _db_manager = DatabaseManager(config)
        await _db_manager.initialize()
    return _db_manager