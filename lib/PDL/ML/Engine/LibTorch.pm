package PDL::ML::Engine::LibTorch;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use XSLoader;

our $VERSION = '0.013';
XSLoader::load('PDL::ML::Engine::LibTorch', $VERSION);

sub new {
  my ($class, %args) = @_;
  croak 'model => $path is required' unless defined $args{model};
  my $ptr = _xs_load($args{model}, $args{cuda} ? 1 : 0);
  return bless { _ptr => $ptr, model => $args{model} }, $class;
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

1;

__END__

=head1 NAME

PDL::ML::Engine::LibTorch - PyTorch / LibTorch C++ tensor and inference engine for PDL ndarrays

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
