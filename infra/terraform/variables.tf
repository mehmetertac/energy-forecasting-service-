variable "location" {
  type        = string
  description = "Azure region (Container Apps free grant is per subscription/month)."
  default     = "westeurope"
}

variable "name_prefix" {
  type        = string
  description = "Prefix for resource names."
  default     = "energy-forecast"
}

variable "image" {
  type        = string
  description = "Container image (public GHCR; no ACR pull secret required)."
}

variable "database_url" {
  type        = string
  description = "Neon Postgres URL for GET /monitoring."
  sensitive   = true
}