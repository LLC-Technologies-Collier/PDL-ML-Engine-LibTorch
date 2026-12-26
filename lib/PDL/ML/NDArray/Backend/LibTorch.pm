package PDL::ML::NDArray::Backend::LibTorch;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use PDL::ML::Engine::LibTorch ();
use PDL::ML::Engine::LibTorch::Tensor ();

our $VERSION = '0.017';

sub name         { 'libtorch' }
sub is_available { return 1 }

sub supports_device {
    my ($class, $device) = @_;
    return 1 if !defined $device || $device eq 'cpu';
    return $device =~ /^(?:cuda(?::\d+)?|mps|rocm(?::\d+)?)$/ ? 1 : 0;
}

sub from_pdl {
    my ($class, $pdl, %opts) = @_;
    return PDL::ML::Engine::LibTorch::Tensor->from_pdl(
        $pdl,
        device        => $opts{device} // 'cpu',
        requires_grad => $opts{requires_grad} ? 1 : 0,
    );
}

sub to_pdl   { my ($class, $h) = @_; return $h->to_pdl }
sub shape    { my ($class, $h) = @_; return $h->shape }
sub dtype    { my ($class, $h) = @_; return $h->dtype }
sub nelem    { my ($class, $h) = @_; return $h->nelem }
sub data_ptr { my ($class, $h) = @_; return $h->data_ptr }
sub clone    { my ($class, $h) = @_; return $h->detach }

1;

__END__

=head1 NAME

PDL::ML::NDArray::Backend::LibTorch - LibTorch backend adapter for PDL::ML::NDArray

=head1 DESCRIPTION

Fills the C<libtorch> backend slot of L<PDL::ML::NDArray>, delegating
ndarray storage and device placement to L<PDL::ML::Engine::LibTorch::Tensor>.
L<PDL::ML::NDArray> knows the name of this class and loads it when needed.

The backend has no arithmetic, reductions, activations, or autograd, so those
methods of L<PDL::ML::NDArray> die with it. Use
L<PDL::ML::Engine::LibTorch::Tensor> directly for them.

Requires C<LibTorch E<gt>= 2.1> for C<fp8_e4m3>.

=head1 METHODS

L<PDL::ML::NDArray> calls these class methods. A handle, written C<$h> below,
is a L<PDL::ML::Engine::LibTorch::Tensor>. Dimensions are in PDL order.

=head2 name

=for ref

Name of the backend, C<libtorch>.

=for usage

    my $name = PDL::ML::NDArray::Backend::LibTorch->name;

=head2 is_available

=for ref

Tell whether the backend can be used. Always 1.

=for usage

    my $flag = PDL::ML::NDArray::Backend::LibTorch->is_available;

If LibTorch is missing, loading this module fails instead.

=head2 supports_device

=for ref

Tell whether the backend accepts a device name.

=for usage

    my $flag = PDL::ML::NDArray::Backend::LibTorch->supports_device('cuda');

Returns 1 for C<cpu>, C<cuda>, C<cuda:N>, C<mps>, C<rocm>, C<rocm:N>, and
C<undef>, and 0 for others. It checks only the name, not whether the device is
present. LibTorch itself has no device called C<rocm>, so L</from_pdl> dies for
it. ROCm builds of LibTorch use the name C<cuda>.

=head2 from_pdl

=for ref

Make a handle from a copy of a PDL ndarray.

=for usage

    my $h = PDL::ML::NDArray::Backend::LibTorch->from_pdl($pdl,
        device        => 'cpu',
        requires_grad => 0,
    );

The options are shown with their defaults. See
L<PDL::ML::Engine::LibTorch::Tensor/from_pdl> for types and errors.

=head2 to_pdl

=for ref

Copy a handle into a PDL ndarray in host memory.

=for usage

    my $pdl = PDL::ML::NDArray::Backend::LibTorch->to_pdl($h);

=head2 shape

=for ref

Dimensions of a handle.

=for usage

    my @dims = PDL::ML::NDArray::Backend::LibTorch->shape($h);

Returns an array reference in scalar context.

=head2 dtype

=for ref

Name of the element type, such as C<float>.

=for usage

    my $dtype = PDL::ML::NDArray::Backend::LibTorch->dtype($h);

See L<PDL::ML::Engine::LibTorch::Tensor/dtype> for the names.

=head2 nelem

=for ref

Number of elements.

=for usage

    my $n = PDL::ML::NDArray::Backend::LibTorch->nelem($h);

=head2 data_ptr

=for ref

Address of the first element, as an integer.

=for usage

    my $address = PDL::ML::NDArray::Backend::LibTorch->data_ptr($h);

For a handle on a GPU this is not a host address.

=head2 clone

=for ref

Copy a handle, without its autograd history.

=for usage

    my $copy = PDL::ML::NDArray::Backend::LibTorch->clone($h);

=head1 AUTHOR

C.J. Collier <cjac@google.com>

=head1 LICENSE

Same terms as Perl itself.

=cut
