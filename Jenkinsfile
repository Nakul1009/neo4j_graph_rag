pipeline {
    agent any

    environment {
        IMAGE_REPO      = "neo4j-graphrag-app"
        IMAGE_TAG       = "${env.BUILD_NUMBER}"
        CONTAINER_NAME  = "graphrag-app-prod"
        REGISTRY_CREDS  = "dockerhub-credentials"
        NVIDIA_KEY_CRED = "nvidia-api-key"
    }

    stages {
        stage('1. Checkout Code') {
            steps {
                checkout scm
            }
        }

        stage('2. Build Docker Image') {
            steps {
                withCredentials([usernamePassword(
                    credentialsId: "${REGISTRY_CREDS}",
                    usernameVariable: 'DOCKER_USERNAME',
                    passwordVariable: 'DOCKER_PASSWORD'
                )]) {
                    sh '''
                        docker build \
                          -t "$DOCKER_USERNAME/$IMAGE_REPO:$IMAGE_TAG" \
                          -t "$DOCKER_USERNAME/$IMAGE_REPO:latest" .
                    '''
                }
            }
        }

        stage('3. Run Automated Tests') {
            steps {
                withCredentials([usernamePassword(
                    credentialsId: "${REGISTRY_CREDS}",
                    usernameVariable: 'DOCKER_USERNAME',
                    passwordVariable: 'DOCKER_PASSWORD'
                )]) {
                    sh '''
                        docker run --rm "$DOCKER_USERNAME/$IMAGE_REPO:$IMAGE_TAG" \
                          python3 -m py_compile main.py loop_faqs.py core/llm_setup.py core/pdf_ingestor.py core/rag_engine.py
                        docker run --rm "$DOCKER_USERNAME/$IMAGE_REPO:$IMAGE_TAG" pytest -v
                    '''
                }
            }
        }

        stage('4. Push Image to Docker Hub') {
            steps {
                withCredentials([usernamePassword(
                    credentialsId: "${REGISTRY_CREDS}",
                    usernameVariable: 'DOCKER_USERNAME',
                    passwordVariable: 'DOCKER_PASSWORD'
                )]) {
                    sh '''
                        echo "$DOCKER_PASSWORD" | docker login -u "$DOCKER_USERNAME" --password-stdin
                        docker push "$DOCKER_USERNAME/$IMAGE_REPO:$IMAGE_TAG"
                        docker push "$DOCKER_USERNAME/$IMAGE_REPO:latest"
                    '''
                }
            }
        }

        stage('5. Deploy GraphRAG Container') {
            steps {
                withCredentials([
                    usernamePassword(
                        credentialsId: "${REGISTRY_CREDS}",
                        usernameVariable: 'DOCKER_USERNAME',
                        passwordVariable: 'DOCKER_PASSWORD'
                    ),
                    string(credentialsId: "${NVIDIA_KEY_CRED}", variable: 'NVIDIA_API_KEY')
                ]) {
                    sh '''
                        docker stop "$CONTAINER_NAME" || true
                        docker rm "$CONTAINER_NAME" || true
                        docker run -d \
                          --name "$CONTAINER_NAME" \
                          --restart unless-stopped \
                          --add-host=host.docker.internal:host-gateway \
                          -e NVIDIA_API_KEY="$NVIDIA_API_KEY" \
                          -e NVIDIA_MODEL="minimaxai/minimax-m3.1-flash" \
                          -e NVIDIA_EMBED_MODEL="nvidia/nemotron-3.5-embed-1b" \
                          -e NEO4J_URI="bolt://host.docker.internal:7687" \
                          -e NEO4J_USERNAME="neo4j" \
                          -e NEO4J_PASSWORD="GraphRag@2026" \
                          "$DOCKER_USERNAME/$IMAGE_REPO:$IMAGE_TAG"
                    '''
                }
            }
        }

        stage('6. Verify Neo4j GraphRAG End-to-End') {
            steps {
                sh '''
                    docker exec "$CONTAINER_NAME" python3 main.py stats
                    docker exec "$CONTAINER_NAME" python3 main.py ask "What is a Data Fiduciary under the DPDP Act?" --k 3
                '''
            }
        }
    }

    post {
        always {
            sh 'docker logout || true'
            sh 'docker image prune -f || true'
        }
        success {
            echo "Deployment succeeded: Build #${IMAGE_TAG} is live as ${CONTAINER_NAME}."
        }
    }
}
