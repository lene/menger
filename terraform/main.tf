# Get current VPC (default VPC)
data "aws_vpc" "default" {
  default = true
}

# Get existing subnets in the default VPC (optionally filtered by AZ)
data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }

  dynamic "filter" {
    for_each = var.availability_zone != "" ? [1] : []
    content {
      name   = "availability-zone"
      values = [var.availability_zone]
    }
  }
}

# Create a subnet if none exist in the default VPC (or in the specified AZ)
resource "aws_subnet" "default" {
  count                   = length(data.aws_subnets.default.ids) == 0 ? 1 : 0
  vpc_id                  = data.aws_vpc.default.id
  cidr_block              = "172.31.0.0/20"
  availability_zone       = var.availability_zone != "" ? var.availability_zone : null
  map_public_ip_on_launch = true

  tags = {
    Name    = "${var.project_name}-subnet"
    Project = var.project_name
  }
}

# Determine which subnet to use (existing or newly created)
locals {
  subnet_id = length(data.aws_subnets.default.ids) > 0 ? data.aws_subnets.default.ids[0] : aws_subnet.default[0].id
}

# Security group for SSH and X11 forwarding
resource "aws_security_group" "nvidia_dev" {
  name_prefix = "${var.project_name}-"
  description = "Security group for NVIDIA development spot instance"
  vpc_id      = data.aws_vpc.default.id

  # SSH access
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = var.allowed_ssh_cidrs
    description = "SSH access"
  }

  # X11 forwarding (typically uses SSH tunnel, but included for reference)
  ingress {
    from_port   = 6000
    to_port     = 6063
    protocol    = "tcp"
    cidr_blocks = var.allowed_ssh_cidrs
    description = "X11 forwarding"
  }

  # Outbound internet access
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Allow all outbound traffic"
  }

  tags = {
    Name      = "${var.project_name}-sg"
    Project   = var.project_name
    MengerRun = var.run_id
  }
}

# SSH key pair
resource "aws_key_pair" "deployer" {
  key_name_prefix = "${var.project_name}-"
  public_key      = var.user_public_key

  tags = {
    Name      = "${var.project_name}-key"
    Project   = var.project_name
    MengerRun = var.run_id
  }
}

# Spot instance request
resource "aws_spot_instance_request" "nvidia_dev" {
  ami                            = var.ami_id
  instance_type                  = var.instance_type
  spot_price                     = var.max_spot_price
  wait_for_fulfillment           = true
  spot_type                      = "one-time"
  instance_interruption_behavior = "terminate"
  # The dead-man timer in user-data.sh shuts the OS down; for a one-time spot instance that must
  # end it (terminate), never stop it (a stopped instance keeps its 100 GB volume billed).
  instance_initiated_shutdown_behavior = "terminate"
  valid_until                          = var.spot_valid_minutes > 0 ? timeadd(timestamp(), "${var.spot_valid_minutes}m") : null

  key_name               = aws_key_pair.deployer.key_name
  vpc_security_group_ids = [aws_security_group.nvidia_dev.id]
  subnet_id              = local.subnet_id

  user_data = templatefile("${path.module}/user-data.sh", {
    menger_branch = var.menger_branch
    build_menger  = var.build_menger
    max_minutes   = var.max_minutes
  })

  root_block_device {
    volume_size           = 100
    volume_type           = "gp3"
    delete_on_termination = true
  }

  tags = {
    Name           = "${var.project_name}-spot"
    Project        = var.project_name
    AutoTerminate  = var.auto_terminate
    MaxSessionCost = var.max_session_cost
    MengerRun      = var.run_id
  }

  lifecycle {
    # timestamp() differs on every run; the request is made once
    ignore_changes = [valid_until]

    precondition {
      condition     = var.allow_subnet_creation || length(data.aws_subnets.default.ids) > 0
      error_message = "The default VPC has no subnet${var.availability_zone != "" ? " in ${var.availability_zone}" : ""}, and creating the fixed-CIDR fallback subnet is refused (several instances at once would collide on it). Create a subnet or pick another availability zone."
    }
  }
}

# Tag the actual instance (spot requests don't propagate tags to instances)
resource "aws_ec2_tag" "instance_tags" {
  for_each = {
    Name           = "${var.project_name}-instance"
    Project        = var.project_name
    AutoTerminate  = var.auto_terminate
    MaxSessionCost = var.max_session_cost
    MengerRun      = var.run_id
  }

  resource_id = aws_spot_instance_request.nvidia_dev.spot_instance_id
  key         = each.key
  value       = each.value
}
