#!/bin/bash
# Wan2.2 FastAPI服务器启动脚本

set -e

# 默认配置
HOST="0.0.0.0"
PORT="8000"
WORKERS="1"
OUTPUT_DIR="/tmp/wan2_api_outputs"

# 显示使用帮助
show_help() {
    cat << EOF
Wan2.2 Video Generation API Server

使用方法:
    $0 [选项]

选项:
    -h, --help              显示此帮助信息
    --host HOST             服务器主机地址 (默认: $HOST)
    --port PORT             服务器端口 (默认: $PORT)
    --workers WORKERS       工作进程数 (默认: $WORKERS)
    --output-dir DIR        输出目录 (默认: $OUTPUT_DIR)

示例:
    # 使用默认配置启动
    $0
    
    # 自定义端口和输出目录
    $0 --port 8080 --output-dir /data/wan2_outputs
    
    # 多进程模式 (注意: 多进程模式下显存使用会增加)
    $0 --workers 2

注意事项:
    1. 请确保已安装所需依赖: pip install -r requirements.txt -r requirements_api.txt
    2. 请确保模型文件已下载并配置正确路径
    3. 多进程模式会增加显存使用，请根据GPU情况调整
    4. 输出目录需要有写入权限
EOF
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "未知选项: $1"
            echo "使用 $0 --help 查看帮助"
            exit 1
            ;;
    esac
done

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Wan2.2 Video Generation API Server"
echo "=================================="

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 python3 命令"
    exit 1
fi

echo "Python版本: $(python3 --version)"

# 检查依赖文件
if [[ ! -f "requirements.txt" ]]; then
    echo "错误: 未找到 requirements.txt 文件"
    exit 1
fi

if [[ ! -f "requirements_api.txt" ]]; then
    echo "错误: 未找到 requirements_api.txt 文件"
    exit 1
fi

if [[ ! -f "api_server.py" ]]; then
    echo "错误: 未找到 api_server.py 文件"
    exit 1
fi

# 检查输出目录
if [[ ! -d "$OUTPUT_DIR" ]]; then
    echo "创建输出目录: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

if [[ ! -w "$OUTPUT_DIR" ]]; then
    echo "错误: 输出目录 $OUTPUT_DIR 没有写入权限"
    exit 1
fi

# 检查GPU
if command -v nvidia-smi &> /dev/null; then
    echo "GPU信息:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits | while IFS=, read -r index name total free; do
        echo "  GPU $index: $name (${total}MB total, ${free}MB free)"
    done
else
    echo "警告: 未找到 nvidia-smi 命令，无法检查GPU状态"
fi

echo ""
echo "启动配置:"
echo "  主机地址: $HOST"
echo "  端口: $PORT"
echo "  工作进程数: $WORKERS"
echo "  输出目录: $OUTPUT_DIR"
echo ""

# 检查端口是否被占用
if command -v netstat &> /dev/null; then
    if netstat -tln | grep -q ":$PORT "; then
        echo "警告: 端口 $PORT 可能已被占用"
        echo "如果启动失败，请尝试使用其他端口: $0 --port 8001"
    fi
fi

# 启动服务器
echo "正在启动 Wan2.2 API 服务器..."
echo "按 Ctrl+C 停止服务器"
echo ""

# 设置环境变量
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# 启动命令
exec python3 api_server.py \
    --host "$HOST" \
    --port "$PORT" \
    --workers "$WORKERS" \
    --output-dir "$OUTPUT_DIR"
