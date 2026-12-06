//! Universal OpenAI-compatible LLM Client for ShrestiDB
//!
//! Connects to any OpenAI-compatible API endpoint:
//! - OpenAI (https://api.openai.com/v1)
//! - Google Gemini (via OpenAI compatibility: https://generativelanguage.googleapis.com/v1beta/openai)
//! - Local Ollama (http://localhost:11434/v1)
//! - Groq / DeepSeek / Together / Anthropic via proxy

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMConfig {
    /// Base URL (e.g. "https://api.openai.com/v1", "http://localhost:11434/v1", "https://generativelanguage.googleapis.com/v1beta/openai")
    pub endpoint: String,
    /// API key (empty for local providers like Ollama)
    pub api_key: String,
    /// Model name (e.g. "gemini-1.5-flash", "gpt-4o-mini", "llama3.2", "qwen2.5-coder")
    pub model: String,
    /// Temperature for sampling
    pub temperature: f32,
}

impl Default for LLMConfig {
    fn default() -> Self {
        // Read configuration from environment variables if present
        let api_key = std::env::var("SHRESTIDB_AI_API_KEY").unwrap_or_default();

        let endpoint = std::env::var("SHRESTIDB_AI_ENDPOINT").unwrap_or_else(|_| {
            if !api_key.trim().is_empty() {
                "https://api.openai.com/v1".to_string()
            } else {
                "http://127.0.0.1:11434/v1".to_string()
            }
        });

        let model = std::env::var("SHRESTIDB_AI_MODEL").unwrap_or_else(|_| {
            if endpoint.contains("11434") || endpoint.contains("localhost") || endpoint.contains("127.0.0.1") {
                // Default to llama3.2:1b for fast interactive CPU inference (~8s vs ~5min for 3b).
                "llama3.2:1b".to_string()
            } else {
                "gpt-4o-mini".to_string()
            }
        });

        Self {
            endpoint,
            api_key,
            model,
            temperature: 0.1,
        }
    }
}

#[derive(Debug, Serialize)]
struct OpenAIRequest {
    model: String,
    messages: Vec<OpenAIMessage>,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    choices: Vec<OpenAIChoice>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIMessage,
}

pub struct LLMClient {
    config: LLMConfig,
    client: reqwest::Client,
}

#[derive(Debug)]
pub enum CompletionError {
    RateLimited,
    Unavailable,
}

impl LLMClient {
    pub fn new(config: LLMConfig) -> Self {
        // Use a generous timeout for local LLM inference on CPU (e.g. big analysis or multi-turn reasoning
        // on CPU can take 10-20 minutes). Allow up to 30 minutes (1800s) for local providers.
        let timeout_secs = if config.endpoint.contains("localhost") || config.endpoint.contains("127.0.0.1") {
            1800u64 // Local providers: 30 minutes to allow thorough big analysis on CPU
        } else {
            120u64  // Cloud providers: up to 2 minutes
        };
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(timeout_secs))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            config,
            client,
        }
    }

    /// Check if this client is configured with active credentials or a local endpoint
    pub fn is_configured(&self) -> bool {
        !self.config.api_key.trim().is_empty()
            || self.config.endpoint.contains("localhost")
            || self.config.endpoint.contains("127.0.0.1")
    }

    /// Human-readable provider name inferred from endpoint
    pub fn provider_name(&self) -> String {
        let ep = self.config.endpoint.to_lowercase();
        if ep.contains("11434") || ep.contains("ollama") {
            "Ollama".to_string()
        } else if ep.contains("openai.com") {
            "OpenAI".to_string()
        } else if ep.contains("generativelanguage.googleapis.com") {
            "Gemini".to_string()
        } else if ep.contains("groq.com") {
            "Groq".to_string()
        } else if ep.contains("localhost") || ep.contains("127.0.0.1") {
            "Local LLM".to_string()
        } else {
            "Cloud LLM".to_string()
        }
    }

    pub fn model_name(&self) -> &str {
        &self.config.model
    }

    pub fn endpoint(&self) -> &str {
        &self.config.endpoint
    }

    /// Send a chat completion request to the provider
    pub async fn chat_completion(
        &self,
        system_prompt: &str,
        user_message: &str,
        history: &[crate::ai::ChatMessage],
    ) -> Result<String, CompletionError> {
        let mut messages = Vec::new();
        messages.push(OpenAIMessage {
            role: "system".to_string(),
            content: system_prompt.to_string(),
        });

        for msg in history {
            messages.push(OpenAIMessage {
                role: msg.role.clone(),
                content: msg.content.clone(),
            });
        }

        messages.push(OpenAIMessage {
            role: "user".to_string(),
            content: user_message.to_string(),
        });

        let req_body = OpenAIRequest {
            model: self.config.model.clone(),
            messages,
            temperature: self.config.temperature,
            // Leave headroom under the hosted Groq account's output-token limit.
            max_tokens: Some(if self.provider_name() == "Groq" { 512 } else { 1024 }),
        };

        let url = format!("{}/chat/completions", self.config.endpoint.trim_end_matches('/'));

        let mut req = self.client.post(&url)
            .json(&req_body)
            .header("Content-Type", "application/json");

        if !self.config.api_key.is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.config.api_key));
        }

        let resp = req.send().await.map_err(|_| CompletionError::Unavailable)?;

        if !resp.status().is_success() {
            return Err(if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                CompletionError::RateLimited
            } else {
                CompletionError::Unavailable
            });
        }

        let data: OpenAIResponse = resp.json().await.map_err(|_| CompletionError::Unavailable)?;

        data.choices
            .first()
            .map(|c| c.message.content.clone())
            .ok_or(CompletionError::Unavailable)
    }
}

