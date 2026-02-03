#!/bin/bash

# Production Deployment Script for DeepSHM
# Automated deployment with health checks and rollback capability

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DEPLOYMENT_ENV="${DEPLOYMENT_ENV:-production}"
VERSION="${VERSION:-$(git rev-parse --short HEAD)}"
REGISTRY="${REGISTRY:-deepshm.azurecr.io}"
NAMESPACE="${NAMESPACE:-deepshm-production}"
TIMEOUT="${TIMEOUT:-600}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Error handling
cleanup() {
    local exit_code=$?
    if [ $exit_code -ne 0 ]; then
        log_error "Deployment failed with exit code $exit_code"
        if [ "${ROLLBACK_ON_FAILURE:-true}" = "true" ]; then
            log_warning "Initiating rollback..."
            rollback_deployment
        fi
    fi
    exit $exit_code
}

trap cleanup EXIT

# Pre-deployment checks
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check required tools
    local required_tools=("docker" "kubectl" "helm" "git")
    for tool in "${required_tools[@]}"; do
        if ! command -v "$tool" &> /dev/null; then
            log_error "$tool is required but not installed"
            exit 1
        fi
    done
    
    # Check Kubernetes connection
    if ! kubectl cluster-info &> /dev/null; then
        log_error "Cannot connect to Kubernetes cluster"
        exit 1
    fi
    
    # Check namespace exists
    if ! kubectl get namespace "$NAMESPACE" &> /dev/null; then
        log_warning "Namespace $NAMESPACE does not exist, creating..."
        kubectl create namespace "$NAMESPACE"
    fi
    
    # Check Docker registry access
    if ! docker login "$REGISTRY" &> /dev/null; then
        log_error "Cannot authenticate with Docker registry $REGISTRY"
        exit 1
    fi
    
    log_success "Prerequisites check passed"
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building Docker image..."
    
    local image_tag="$REGISTRY/deepshm/api:$VERSION"
    local latest_tag="$REGISTRY/deepshm/api:latest"
    
    # Build image with build args
    docker build \
        --file "$PROJECT_ROOT/docker/Dockerfile.production" \
        --build-arg BUILD_DATE="$(date -u +'%Y-%m-%dT%H:%M:%SZ')" \
        --build-arg VERSION="$VERSION" \
        --build-arg GIT_COMMIT="$(git rev-parse HEAD)" \
        --tag "$image_tag" \
        --tag "$latest_tag" \
        "$PROJECT_ROOT"
    
    # Security scan
    log_info "Running security scan..."
    if command -v trivy &> /dev/null; then
        trivy image --exit-code 1 --severity HIGH,CRITICAL "$image_tag"
    else
        log_warning "Trivy not found, skipping security scan"
    fi
    
    # Push images
    log_info "Pushing Docker images..."
    docker push "$image_tag"
    docker push "$latest_tag"
    
    log_success "Docker image built and pushed: $image_tag"
}

# Deploy database migrations
run_migrations() {
    log_info "Running database migrations..."
    
    # Create migration job
    cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: deepshm-migration-$VERSION
  namespace: $NAMESPACE
spec:
  template:
    spec:
      containers:
      - name: migration
        image: $REGISTRY/deepshm/api:$VERSION
        command: ["python", "-m", "alembic", "upgrade", "head"]
        env:
        - name: DB_HOST
          value: "postgres-service"
        - name: DB_USER
          value: "deepshm"
        - name: DB_PASSWORD
          valueFrom:
            secretKeyRef:
              name: deepshm-secrets
              key: db-password
        - name: DB_NAME
          value: "deepshm_prod"
      restartPolicy: Never
  backoffLimit: 3
EOF
    
    # Wait for migration to complete
    kubectl wait --for=condition=complete job/deepshm-migration-$VERSION -n "$NAMESPACE" --timeout=300s
    
    log_success "Database migrations completed"
}

# Deploy application
deploy_application() {
    log_info "Deploying application..."
    
    # Update image tag in deployment
    kubectl set image deployment/deepshm-api deepshm-api="$REGISTRY/deepshm/api:$VERSION" -n "$NAMESPACE"
    
    # Wait for rollout to complete
    kubectl rollout status deployment/deepshm-api -n "$NAMESPACE" --timeout="${TIMEOUT}s"
    
    log_success "Application deployment completed"
}

# Health checks
run_health_checks() {
    log_info "Running health checks..."
    
    local max_attempts=30
    local attempt=1
    
    while [ $attempt -le $max_attempts ]; do
        log_info "Health check attempt $attempt/$max_attempts"
        
        # Get service endpoint
        local service_ip=$(kubectl get service deepshm-api-service -n "$NAMESPACE" -o jsonpath='{.spec.clusterIP}')
        
        # Check health endpoint
        if kubectl run health-check-$VERSION --rm -i --restart=Never --image=curlimages/curl -- \
           curl -f "http://$service_ip:8000/health" &> /dev/null; then
            log_success "Health check passed"
            kubectl delete pod health-check-$VERSION -n "$NAMESPACE" --ignore-not-found=true
            return 0
        fi
        
        sleep 10
        ((attempt++))
    done
    
    log_error "Health checks failed after $max_attempts attempts"
    return 1
}

# Performance tests
run_performance_tests() {
    log_info "Running performance tests..."
    
    # Create performance test job
    cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: deepshm-perf-test-$VERSION
  namespace: $NAMESPACE
spec:
  template:
    spec:
      containers:
      - name: perf-test
        image: loadimpact/k6:latest
        command: ["k6", "run", "--vus", "10", "--duration", "30s", "/scripts/load-test.js"]
        volumeMounts:
        - name: test-scripts
          mountPath: /scripts
      volumes:
      - name: test-scripts
        configMap:
          name: perf-test-scripts
      restartPolicy: Never
  backoffLimit: 1
EOF
    
    # Wait for test completion
    if kubectl wait --for=condition=complete job/deepshm-perf-test-$VERSION -n "$NAMESPACE" --timeout=300s; then
        log_success "Performance tests passed"
    else
        log_warning "Performance tests failed or timed out"
    fi
}

# Rollback deployment
rollback_deployment() {
    log_warning "Rolling back deployment..."
    
    # Get previous revision
    local previous_revision=$(kubectl rollout history deployment/deepshm-api -n "$NAMESPACE" | tail -2 | head -1 | awk '{print $1}')
    
    if [ -n "$previous_revision" ]; then
        kubectl rollout undo deployment/deepshm-api --to-revision="$previous_revision" -n "$NAMESPACE"
        kubectl rollout status deployment/deepshm-api -n "$NAMESPACE" --timeout="${TIMEOUT}s"
        log_success "Rollback completed to revision $previous_revision"
    else
        log_error "No previous revision found for rollback"
    fi
}

# Cleanup old resources
cleanup_old_resources() {
    log_info "Cleaning up old resources..."
    
    # Remove old migration jobs (keep last 5)
    kubectl get jobs -n "$NAMESPACE" -o name | grep "deepshm-migration" | sort -r | tail -n +6 | xargs -r kubectl delete -n "$NAMESPACE"
    
    # Remove old performance test jobs
    kubectl get jobs -n "$NAMESPACE" -o name | grep "deepshm-perf-test" | sort -r | tail -n +3 | xargs -r kubectl delete -n "$NAMESPACE"
    
    # Remove old replica sets (keep last 3)
    kubectl get rs -n "$NAMESPACE" -o name | grep "deepshm-api" | sort -r | tail -n +4 | xargs -r kubectl delete -n "$NAMESPACE"
    
    log_success "Cleanup completed"
}

# Send deployment notification
send_notification() {
    local status=$1
    local message=$2
    
    if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
        curl -X POST -H 'Content-type: application/json' \
            --data "{\"text\":\"DeepSHM Deployment $status: $message\"}" \
            "$SLACK_WEBHOOK_URL" || true
    fi
    
    if [ -n "${TEAMS_WEBHOOK_URL:-}" ]; then
        curl -X POST -H 'Content-type: application/json' \
            --data "{\"text\":\"DeepSHM Deployment $status: $message\"}" \
            "$TEAMS_WEBHOOK_URL" || true
    fi
}

# Main deployment function
main() {
    log_info "Starting DeepSHM deployment (version: $VERSION, environment: $DEPLOYMENT_ENV)"
    
    # Pre-deployment
    check_prerequisites
    
    # Build and deploy
    build_and_push_image
    run_migrations
    deploy_application
    
    # Post-deployment validation
    run_health_checks
    
    if [ "${RUN_PERF_TESTS:-false}" = "true" ]; then
        run_performance_tests
    fi
    
    # Cleanup
    cleanup_old_resources
    
    # Success notification
    send_notification "SUCCESS" "Version $VERSION deployed successfully to $DEPLOYMENT_ENV"
    
    log_success "Deployment completed successfully!"
    log_info "Application URL: https://api.deepshm.airbus.com"
    log_info "Monitoring: https://grafana.deepshm.airbus.com"
    log_info "Documentation: https://api.deepshm.airbus.com/docs"
}

# Script options
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "rollback")
        rollback_deployment
        ;;
    "health-check")
        run_health_checks
        ;;
    "cleanup")
        cleanup_old_resources
        ;;
    *)
        echo "Usage: $0 {deploy|rollback|health-check|cleanup}"
        exit 1
        ;;
esac