from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from config import settings
from database import engine, Base
from routes import router


def init_database():
    Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    print(f"[音频服务] 数据库初始化完成")
    print(f"[音频服务] 服务端口: {settings.API_PORT}")
    print(f"[音频服务] 上传目录: {settings.UPLOAD_DIR}")
    print(f"[音频服务] 数据库路径: {settings.DB_PATH}")
    yield
    print("[音频服务] 服务关闭")


app = FastAPI(
    title="音频解析与曲库检索服务",
    description="音频解析、特征比对、曲库检索服务 - 支持节奏/旋律/乐器分析、曲风/年代/情绪判定、相似曲目推荐、收藏与歌单管理",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "service": "音频解析与曲库检索服务",
        "version": "1.0.0",
        "status": "running",
        "port": settings.API_PORT,
        "endpoints": {
            "docs": "/docs",
            "redoc": "/redoc",
            "openapi": "/openapi.json",
        }
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "port": settings.API_PORT,
        "max_duration_seconds": settings.MAX_FILE_DURATION,
        "chunk_duration_seconds": settings.CHUNK_DURATION,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
        workers=1,
    )
