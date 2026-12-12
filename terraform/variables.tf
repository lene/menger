variable "region" {
  description = "AWS region to launch the spot instance"
  type        = string
  default     = "us-east-1"
}

variable "availability_zone" {
  description = "AWS availability zone (optional, e.g., us-east-1a). If not specified, uses any available AZ"
  type        = string
  default     = ""
}

variable "instance_type" {
  description = "EC2 instance type with NVIDIA GPU"
  type        = string
  default     = "g4dn.xlarge"
}

variable "max_spot_price" {
  description = "Maximum spot price per hour in USD"
  type        = string
  default     = "0.50"
}

variable "max_session_cost" {
  description = "Maximum total session cost in USD (for monitoring/alerting)"
  type        = number
  default     = 10.00
}

variable "ami_id" {
  description = "Custom AMI ID with CUDA 12.8, OptiX, and dev tools (build with scripts/build-ami.sh)"
  type        = string

  validation {
    condition     = can(regex("^ami-[a-f0-9]{8,}$", var.ami_id))
    error_message = "AMI ID must be in format 'ami-xxxxxxxxx'. Build AMI first with scripts/build-ami.sh"
  }
}

variable "user_public_key" {
  description = "SSH public key for access"
  type        = string
  default     = ""
}

variable "auto_terminate" {
  description = "Enable auto-termination on logout"
  type        = bool
  default     = true
}

variable "allowed_ssh_cidrs" {
  description = "CIDR blocks allowed inbound for SSH (22) and X11 (6000-6063). Set to your own address(es), e.g. [\"203.0.113.4/32\"] — never 0.0.0.0/0 (SonarCloud S6321). No default: apply must supply it via tfvars."
  type        = list(string)
}

variable "project_name" {
  description = "Project name for resource tagging"
  type        = string
  default     = "menger-nvidia-dev"
}

variable "menger_branch" {
  description = "Git branch of menger to clone and build on the instance"
  type        = string
  default     = "main"
}

variable "run_id" {
  description = "Tag MengerRun on every resource: a caller that launches several instances finds its leftovers by it"
  type        = string
  default     = "none"
}

variable "max_minutes" {
  description = "Dead-man timer: the instance shuts itself down this many minutes after boot (0 = none). Set in user-data, so it exists without any ssh."
  type        = number
  default     = 0
}

variable "spot_valid_minutes" {
  description = "The spot request expires this many minutes after it was made if not fulfilled (0 = never): an orphaned request cannot start an instance hours later"
  type        = number
  default     = 0
}

variable "allow_subnet_creation" {
  description = "Create the fixed-CIDR fallback subnet when the default VPC has none. Several instances at once would collide on it: callers set false."
  type        = bool
  default     = true
}

variable "build_menger" {
  description = "Clone menger and build it on the instance at boot (sbt stage, about 30 minutes). Set false when the caller ships a build."
  type        = bool
  default     = true
}
